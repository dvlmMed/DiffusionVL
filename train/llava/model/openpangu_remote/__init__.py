"""Vendored openPangu-VL remote code, patched for transformers 5.x on CUDA hosts.

Patches vs the shipped remote code:
  - torch_npu imports guarded (CUDA hosts: NPU fused-attention paths disabled)
  - LossKwargs (removed in transformers 5.x) replaced by a local TypedDict
  - imageprocessor reduced to tensor helpers; the training pipeline uses the
    native Qwen2VL image processor with openPangu's parameters
"""
from .configuration_openpangu_vl import OpenPanguVLConfig, OpenPanguVLTextConfig, OpenPanguVLVisionConfig
from .modeling_openpangu_embedded import (
    PanguEmbeddedAttention,
    PanguEmbeddedConfig,
    PanguEmbeddedModel,
    PanguEmbeddedPreTrainedModel,
    apply_rotary_pos_emb,
    eager_attention_forward,
)
from .modeling_openpangu_vl import (
    OpenPanguVLTextModel,
    OpenPanguVisionRotaryEmbedding,
    OpenPanguVisionTransformerPretrainedModel,
    OpenPanguVLPatchMerger,
    OpenPanguVLRotaryEmbedding,
    ProjectionSingle,
)
from transformers.modeling_utils import ALL_ATTENTION_FUNCTIONS  # noqa: F401  (re-export for subclass modules)

def reinit_rope_buffers(model):
    """Recompute non-persistent `inv_freq` rope buffers after a meta-device
    from_pretrained load.

    inv_freq is registered with persistent=False (not in any state dict), so a
    low_cpu_mem_usage/meta-device load leaves it as uninitialized memory
    instead of the values computed in __init__. Any module exposing
    `inv_freq` gets its buffer recomputed here with its own formula.
    """
    import torch
    for module in model.modules():
        if not hasattr(module, "inv_freq") or not isinstance(module.inv_freq, torch.Tensor):
            continue
        device = module.inv_freq.device
        if hasattr(module, "rope_init_fn") and getattr(module, "config", None) is not None:
            inv_freq, attention_scaling = module.rope_init_fn(module.config, device)
            module.inv_freq = inv_freq.to(device=device, dtype=torch.float32)
            if hasattr(module, "attention_scaling"):
                module.attention_scaling = attention_scaling
        elif hasattr(module, "dim") and hasattr(module, "theta"):
            dim, theta = module.dim, getattr(module, "theta", 10000.0)
            inv_freq = 1.0 / (
                theta ** (torch.arange(0, dim, 2, dtype=torch.float32, device=device) / dim)
            )
            module.inv_freq = inv_freq
        elif isinstance(module, OpenPanguVisionRotaryEmbedding):
            # The vision rotary keeps neither `dim` nor `theta` (only the buffer,
            # of length dim // 2, built with theta=10000), so it matched none of
            # the branches above and stayed uninitialized after a meta-device
            # load, which corrupted every vision attention layer.
            dim = module.inv_freq.numel() * 2
            module.inv_freq = 1.0 / (
                10000.0 ** (torch.arange(0, dim, 2, dtype=torch.float32, device=device) / dim)
            )
