"""Use a Transformers text checkpoint as a Legommenders item encoder."""

import re

import torch
from torch import nn

from model.inputer.concat_inputer import ConcatInputer
from model.operators.base_operator import BaseOperator, BaseOperatorConfig


class ExternalHFOperatorConfig(BaseOperatorConfig):
    def __init__(
        self,
        model_id: str,
        revision: str = "main",
        tokenizer_id: str = "",
        tokenizer_revision: str = "",
        encoding_mode: str = "contextual",
        freeze_backbone: bool = True,
        freeze_token_embeddings: bool = True,
        use_lora: bool = False,
        lora_alpha: int = 128,
        lora_r: int = 32,
        lora_dropout: float = 0.1,
        lora_target_modules: str = "",
        tune_from: int = 0,
        **kwargs,
    ):
        self.checkpoint_dir = kwargs.pop("checkpoint_dir", None)
        self.context_width = kwargs.pop("context_width", None)
        self.context_limit = kwargs.pop("context_limit", None)
        # UniTok stores the checkpoint's actual special token IDs with each text field.
        kwargs["inputer_config"] = {"use_cls_token": False, "use_sep_token": False}
        super().__init__(**kwargs)
        self.model_id = model_id
        self.revision = revision
        self.tokenizer_id = tokenizer_id
        self.tokenizer_revision = tokenizer_revision
        self.encoding_mode = encoding_mode
        self.freeze_backbone = freeze_backbone
        self.freeze_token_embeddings = freeze_token_embeddings
        self.use_lora = use_lora
        self.lora_alpha = lora_alpha
        self.lora_r = lora_r
        self.lora_dropout = lora_dropout
        self.lora_target_modules = lora_target_modules
        self.tune_from = tune_from
        if tune_from is not None and type(tune_from) is not int:
            raise ValueError("tune_from must be an integer or null.")
        if use_lora:
            if encoding_mode != "contextual":
                raise ValueError("LoRA requires contextual encoding mode.")
            if type(lora_r) is not int or lora_r < 1:
                raise ValueError("lora_r must be a positive integer.")
            if type(lora_alpha) is not int or lora_alpha < 1:
                raise ValueError("lora_alpha must be a positive integer.")
            if isinstance(lora_dropout, bool) or not isinstance(lora_dropout, (int, float)) or not 0 <= lora_dropout <= 1:
                raise ValueError("lora_dropout must be a number between 0 and 1.")
            if not isinstance(lora_target_modules, str):
                raise ValueError("lora_target_modules must be a comma-separated string.")


class ExternalHFOperator(BaseOperator):
    config_class = ExternalHFOperatorConfig
    inputer_class = ConcatInputer

    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self.backbone = None
        self._train_backbone = False
        config = self.config
        width = config.input_dim
        if config.encoding_mode == "contextual":
            if not config.checkpoint_dir or config.context_width is None:
                raise ValueError("Prepare the external Hugging Face checkpoint before training.")
            from transformers import AutoModel

            self.backbone = AutoModel.from_pretrained(
                config.checkpoint_dir, local_files_only=True,
                trust_remote_code=False, use_safetensors=True,
            )
            if hasattr(self.backbone.config, "use_cache"):
                self.backbone.config.use_cache = False
            layer_prefixes = self._tuning_layer_prefixes()
            if config.use_lora and layer_prefixes != ():
                from peft import LoraConfig, get_peft_model

                targets = [name.strip() for name in config.lora_target_modules.split(",") if name.strip()] or None
                peft_config = LoraConfig(
                    inference_mode=False, r=config.lora_r, lora_alpha=config.lora_alpha,
                    lora_dropout=config.lora_dropout, target_modules=targets,
                    exclude_modules=self._lora_layer_exclusions(layer_prefixes),
                )
                try:
                    self.backbone = get_peft_model(self.backbone, peft_config)
                except ValueError as exc:
                    raise ValueError(f"Cannot apply LoRA to this checkpoint. Check lora_target_modules and tune_from: {exc}") from exc
            else:
                self.backbone.requires_grad_(not config.freeze_backbone and not config.use_lora)
                if layer_prefixes is not None:
                    for name, parameter in self.backbone.named_parameters():
                        parameter.requires_grad_(not config.freeze_backbone and not config.use_lora
                                                 and name.startswith(layer_prefixes))
            # The recommendation inputer supplies the separate, optionally trainable token embeddings.
            self.backbone.get_input_embeddings().requires_grad_(False)
            self._train_backbone = any(p.requires_grad for p in self.backbone.parameters())
            width = config.context_width
        self.projection = nn.Linear(width, config.hidden_size) if width != config.hidden_size else nn.Identity()

    def _tuning_layer_prefixes(self):
        tune_from = self.config.tune_from
        if tune_from is None or tune_from == 0:
            return None
        text_config = self.backbone.config.get_text_config()
        depth = getattr(text_config, "num_hidden_layers", None)
        if type(depth) is not int or depth < 1:
            raise ValueError("Cannot determine this checkpoint's layer count for tune_from. Use 0 for all layers.")
        if not -depth <= tune_from <= depth:
            raise ValueError(f"tune_from must be between {-depth} and {depth} for this {depth}-layer checkpoint.")
        if tune_from < 0:
            tune_from += depth
            self.config.tune_from = tune_from
        if tune_from == 0:
            return None
        # Match OnceOperator/Llama: train layers strictly after the normalized index.
        if tune_from >= depth - 1:
            return ()
        containers = [name for name, module in self.backbone.named_modules()
                      if isinstance(module, nn.ModuleList) and len(module) == depth
                      and name.rsplit(".", 1)[-1] in {"layer", "layers", "h", "block", "blocks"}]
        if len(containers) != 1:
            raise ValueError("Cannot identify a unique transformer layer stack for tune_from. Use 0 for all layers.")
        return tuple(f"{containers[0]}.{index}." for index in range(tune_from + 1, depth))

    @staticmethod
    def _lora_layer_exclusions(layer_prefixes):
        if layer_prefixes is None:
            return None
        allowed = "|".join(re.escape(prefix) for prefix in layer_prefixes)
        # Exclusions also filter explicit full module names, which PEFT's layer selector can bypass.
        return rf"(?!(?:{allowed})).*"

    def get_pretrained_parameter_names(self):
        return ["backbone"]

    def forward(self, embeddings, mask=None, **kwargs):
        config = self.config
        # ConcatInputer returns a CPU mask while token embeddings follow the selected device.
        mask = mask.to(device=embeddings.device)
        output_dtype = embeddings.dtype
        if self.backbone is not None:
            if config.context_limit is not None:
                embeddings = embeddings[:, :config.context_limit]
                mask = mask[:, :config.context_limit]
            if not self._train_backbone:
                self.backbone.eval()
            attention_mask = mask.clone()
            attention_mask[:, 0] |= ~mask.bool().any(dim=1)
            token_dtype = self.backbone.get_input_embeddings().weight.dtype
            embeddings = self.backbone(
                inputs_embeds=embeddings.to(token_dtype), attention_mask=attention_mask,
                return_dict=True,
            ).last_hidden_state
        weights = mask.unsqueeze(-1).to(embeddings.dtype)
        pooled = (embeddings * weights).sum(dim=1) / weights.sum(dim=1).clamp_min(1)
        return self.projection(pooled.to(output_dtype))
