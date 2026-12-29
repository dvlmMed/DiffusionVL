# SPDX-License-Identifier: Apache-2.0
"""SGLang model for DiffusionVL-Qwen3VL (BD3-LM block diffusion).

The checkpoint is a Qwen3-VL converted to block diffusion: the text tower is a
plain Qwen3 decoder and the vision tower is Qwen3-VL's, but the weights are
stored under LLaVA-style names. This module subclasses SGLang's
``Qwen3VLForConditionalGeneration`` and only adds:

1. a weight-name remap so the stock loader consumes the checkpoint, and
2. bidirectional attention inside the denoising block (``ENCODER_ONLY``),
   which is the one thing block diffusion needs from the model.

Everything else (vision encoding, deepstack injection, 3D MRoPE, the paged KV
cache and the block-diffusion scheduler) is the stock SGLang machinery, driven
by ``--dllm-algorithm``.
"""

from typing import Iterable, Tuple

import torch

from sglang.srt.layers.logits_processor import LogitsProcessor
from sglang.srt.layers.radix_attention import AttentionType
from sglang.srt.managers.mm_utils import general_mm_embed_routine
from sglang.srt.models.qwen3_vl import Qwen3VLForConditionalGeneration

# LLaVA-style checkpoint prefix -> the name SGLang's Qwen3-VL loader expects.
# The first match wins, so the vision tower is rewritten before the generic
# ``model.`` rule.
_PREFIX_REMAP = (
    ("model.vision_tower.vision_tower.", "model.visual."),
    ("model.mm_projector.merger.", "model.visual.merger."),
    ("model.layers.", "model.language_model.layers."),
    ("model.embed_tokens.", "model.language_model.embed_tokens."),
    ("model.norm.", "model.language_model.norm."),
    ("lm_head.", "lm_head."),
)


def _remap_weight_name(name: str) -> str:
    for src, dst in _PREFIX_REMAP:
        if name.startswith(src):
            return dst + name[len(src) :]
    return name


class DiffusionVLQwen3VLForConditionalGeneration(Qwen3VLForConditionalGeneration):
    def __init__(self, config, quant_config=None, prefix: str = "") -> None:
        super().__init__(config, quant_config=quant_config, prefix=prefix)
        # Block diffusion attends bidirectionally inside the block being
        # denoised; across blocks the mask stays causal. ENCODER_ONLY is how
        # SGLang's dLLM path (see SDAR) opts a layer into that mask.
        for layer in self.model.layers:
            layer.self_attn.attn.attn_type = AttentionType.ENCODER_ONLY
        # The dLLM runner reads the whole block's logits each denoise step, so
        # the head must not collapse them to next-token logits.
        self.logits_processor = LogitsProcessor(self.config, return_full_logits=True)

    def forward(
        self,
        input_ids: torch.Tensor,
        positions: torch.Tensor,
        forward_batch,
        get_embedding: bool = False,
        pp_proxy_tensors=None,
    ):
        # DiffusionVL P1: a canvas prefill encodes whole prompt blocks for KV
        # only; its logits are unused, so skip the lm_head (a 16k-token canvas
        # would otherwise materialize gigabytes of logits). This mirrors
        # DiffusionGemma's separate context pass.
        if getattr(forward_batch, "dllm_prefill_canvas", False):
            if self.is_mrope_enabled:
                positions = forward_batch.mrope_positions
            if self.language_model_only:
                self.model(
                    input_ids=input_ids,
                    forward_batch=forward_batch,
                    positions=positions,
                    pp_proxy_tensors=pp_proxy_tensors,
                )
            else:
                general_mm_embed_routine(
                    input_ids=input_ids,
                    forward_batch=forward_batch,
                    language_model=self.model,
                    multimodal_model=self,
                    positions=positions,
                    use_deepstack=self.use_deepstack,
                    pp_proxy_tensors=pp_proxy_tensors,
                )
            return None
        return super().forward(
            input_ids,
            positions,
            forward_batch,
            get_embedding=get_embedding,
            pp_proxy_tensors=pp_proxy_tensors,
        )

    def load_weights(self, weights: Iterable[Tuple[str, torch.Tensor]]):
        # The checkpoint stores q/k/v and gate/up projections separately; the
        # base loader fuses them, but only once the name carries the
        # ``language_model`` marker its remapping keys on.
        super().load_weights(
            (_remap_weight_name(name), tensor) for name, tensor in weights
        )
        self._check_loaded_weights()

    def _check_loaded_weights(self) -> None:
        """Fail loudly on a half-loaded tower instead of generating garbage."""
        missing = [
            name
            for name, param in self.named_parameters()
            if param.device.type != "meta" and param.abs().sum().item() == 0
        ]
        if missing:
            sample = ", ".join(missing[:8])
            raise RuntimeError(
                f"{len(missing)} parameters are still all zeros after loading, "
                f"so the checkpoint did not map onto this model: {sample}"
            )


EntryClass = DiffusionVLQwen3VLForConditionalGeneration
