# SPDX-License-Identifier: Apache-2.0
"""openPangu-VL (DiffusionVL block-diffusion) for SGLang.

The text tower is a Qwen2-shaped decoder with attention bias on *all four*
projections, T5-style RMSNorm, a gated SiLU MLP without bias, and an
interleaved 3-axis MRoPE whose lane order comes from openPangu's own
"rarest-first" interleaver (not Qwen3-VL's every-third-lane pattern).

The vision tower lives inside the model under the checkpoint's own names
(``model.vision_tower.vision_tower.*`` and ``model.mm_projector.merger.*``), so
the weights load without any renaming.
"""
import json
import logging
from typing import Iterable, List, Optional, Tuple

import torch
from torch import nn

from sglang.srt.layers.linear import RowParallelLinear
from sglang.srt.layers.radix_attention import RadixAttention
from sglang.kernels.ops.attention.rotary_triton import triton_mrope_fused
from sglang.srt.layers.rotary_embedding.mrope import MRotaryEmbedding
from sglang.srt.layers.rotary_embedding.utils import apply_rotary_emb
from sglang.srt.layers.utils.common import add_prefix
from sglang.srt.managers.mm_utils import pad_mm_tokens
from sglang.srt.managers.req_types import MultimodalInputs
from sglang.srt.model_executor.forward_batch_info import ForwardBatch
from sglang.srt.models.qwen2 import (
    Qwen2Attention,
    Qwen2DecoderLayer,
    Qwen2ForCausalLM,
    Qwen2MLP,
)
from sglang.srt.layers.layernorm import RMSNorm

from sglang_adapter.openpangu_vision import OpenPanguRMSNorm, OpenPanguVisionTransformer

logger = logging.getLogger(__name__)


def _mrope_lane_axes(t: int, h: int, w: int, force_last: bool = True) -> List[int]:
    """Port of openPangu's ``get_mrope_interleaved_id_list``.

    Emits the axis (0=t, 1=h, 2=w) that owns each rotary lane, picking at every
    step the axis whose placed/count ratio is smallest and differing from the
    previous pick. ``force_last`` spends one temporal slot up front and appends
    it at the end.
    """
    if force_last:
        t -= 1
    counts = {0: t, 1: h, 2: w}
    placed = {0: 0, 1: 0, 2: 0}
    rem = dict(counts)
    seq: List[int] = []
    last = None
    for _ in range(t + h + w):
        cands = [k for k in rem if rem[k] > 0 and k != last]
        if not cands:
            cands = [k for k in rem if rem[k] > 0]
        if not cands:
            break
        best = min(cands, key=lambda k: (placed[k] / counts[k] if counts[k] else 0.0, k))
        seq.append(best)
        placed[best] += 1
        rem[best] -= 1
        last = best
    if force_last:
        seq.append(0)
    return seq


class OpenPanguMRotaryEmbedding(MRotaryEmbedding):
    """MRoPE matching the HF openPangu reference exactly.

    HF builds cos/sin per rotary lane from the axis chosen by
    ``get_mrope_interleaved_id_list`` (rarest-first) and rotates with
    ``rotate_half`` (NeoX half-split). SGLang's generic CUDA/Triton path
    assumes either contiguous sections or Qwen3's every-third interleaver and
    GPT-J pairing, so we override the forward methods here and reuse the
    Triton kernel's ``is_interleaved_glm`` branch with our axis map.
    """

    def __init__(self, head_size, rotary_dim, max_position_embeddings, base,
                 is_neox_style, dtype, mrope_section):
        # openPangu always rotates with rotate_half (NeoX-style), whatever
        # flag the caller passes.
        super().__init__(
            head_size,
            rotary_dim,
            max_position_embeddings,
            base,
            True,
            dtype,
            mrope_section=mrope_section,
            mrope_interleaved=False,
        )
        # The reference computes the lane list over mrope_section*2 lanes; the
        # doubled half repeats the same axes, so the first half is enough.
        lanes = _mrope_lane_axes(*mrope_section)
        assert len(lanes) == rotary_dim // 2, (len(lanes), rotary_dim)
        self.lane_axes = torch.tensor(lanes, dtype=torch.long)

    def _lane_cos_sin(self, positions):
        """cos/sin for 2D (3, T, ...) positions, selected per lane axis."""
        cos_sin = self.cos_sin_cache[positions]       # (3, T, rotary_dim)
        cos, sin = cos_sin.chunk(2, dim=-1)           # (3, T, half) each
        idx = self.lane_axes.to(cos.device)
        lanes = torch.arange(idx.numel(), device=cos.device)
        # cos[idx, :, lanes] -> (half, T); transpose -> (T, half)
        cos = cos[idx, :, lanes].transpose(0, 1)
        sin = sin[idx, :, lanes].transpose(0, 1)
        return cos, sin

    def _apply_lane_rope(self, x, cos, sin):
        x_shape = x.shape
        x = x.view(x_shape[0], -1, self.head_size)
        x_rot = x[..., : self.rotary_dim]
        x_pass = x[..., self.rotary_dim :]
        x_rot = apply_rotary_emb(x_rot, cos, sin, True)
        return torch.cat((x_rot, x_pass), dim=-1).reshape(x_shape)

    def forward_native(self, positions, query, key, fused_set_kv_buffer_arg=None):
        assert fused_set_kv_buffer_arg is None
        assert positions.ndim in (1, 2)
        if positions.ndim == 1:
            return super().forward_native(positions, query, key)
        cos, sin = self._lane_cos_sin(positions)
        query = self._apply_lane_rope(query, cos, sin)
        key = self._apply_lane_rope(key, cos, sin)
        return query, key

    def forward_cpu(self, positions, query, key, fused_set_kv_buffer_arg=None):
        # Skip the sgl-kernel AMX op: it assumes contiguous mrope sections.
        return self.forward_native(positions, query, key, fused_set_kv_buffer_arg)

    def forward_triton(self, positions, query, key):
        assert self.mrope_section
        self._match_cos_sin_cache_dtype(query)
        triton_mrope_fused(
            query,
            key,
            self.cos_sin_cache,
            positions,
            self.mrope_section,
            self.head_size,
            self.rotary_dim,
            True,   # mrope_interleaved: select the glm branch below
            True,   # mrope_interleaved_glm: read the explicit axis map
            True,   # is_neox_style: rotate_half
            self.lane_axes.to(query.device),
        )
        return query, key

    def get_cos_sin_with_position(self, positions):
        if positions.ndim == 1:
            return super().get_cos_sin_with_position(positions)
        cos_sin = self.cos_sin_cache[positions]
        last_dim = cos_sin.size(-1)
        cos, sin = cos_sin.chunk(2, dim=-1)
        idx = self.lane_axes.to(cos.device)
        lane = torch.arange(idx.numel(), device=cos.device)
        cos = cos[idx, :, lane]
        sin = sin[idx, :, lane]
        self.position_cos = cos.repeat(1, 2).view(-1, 1, 1, last_dim).contiguous()
        self.position_sin = sin.repeat(1, 2).view(-1, 1, 1, last_dim).contiguous()


class OpenPanguAttention(Qwen2Attention):
    """Qwen2 attention with a biased output projection and openPangu RoPE."""

    def __init__(self, hidden_size, num_heads, num_kv_heads, head_dim=None,
                 layer_id=0, rope_theta=1000000, rope_scaling=None,
                 max_position_embeddings=32768, quant_config=None, prefix=""):
        super().__init__(
            hidden_size=hidden_size,
            num_heads=num_heads,
            num_kv_heads=num_kv_heads,
            head_dim=head_dim,
            layer_id=layer_id,
            rope_theta=rope_theta,
            rope_scaling=rope_scaling,
            max_position_embeddings=max_position_embeddings,
            quant_config=quant_config,
            prefix=prefix,
        )
        # The checkpoint carries o_proj.bias; Qwen2's does not.
        self.o_proj = RowParallelLinear(
            self.total_num_heads * self.head_dim,
            hidden_size,
            bias=True,
            quant_config=quant_config,
            reduce_results=False,
            prefix=add_prefix("o_proj", prefix),
        )
        mrope_section = (rope_scaling or {}).get("mrope_section")
        self.rotary_emb = OpenPanguMRotaryEmbedding(
            self.head_dim,
            self.head_dim,
            max_position_embeddings,
            rope_theta,
            False,
            torch.get_default_dtype(),
            mrope_section,
        )


class OpenPanguDecoderLayer(Qwen2DecoderLayer):
    def __init__(self, config, layer_id: int = 0, start_layer: int = 0,
                 quant_config=None, prefix: str = "", alt_stream=None):
        nn.Module.__init__(self)
        from sglang.srt.hf_transformers import get_rope_config
        from sglang.srt.layers.layer_boundary import append_stages, declare_attn, declare_ffn
        from sglang.srt.layers.layer_boundary.residual.add_norm import NORM_QUANT_READOUT

        self.hidden_size = config.hidden_size
        self.start_layer = start_layer
        rope_theta, rope_scaling = get_rope_config(config)
        # Prefer the raw values parked by _build_text_config: transformers 5
        # rewrites rope_scaling and drops mrope_section.
        raw_section = getattr(config, "_sgl_mrope_section", None)
        raw_theta = getattr(config, "_sgl_rope_theta", None)
        if raw_section:
            rope_scaling = {
                "type": "mrope",
                "rope_type": "default",
                "mrope_section": list(raw_section),
                "mrope_interleaved": True,
            }
            rope_theta = float(raw_theta or rope_theta)
        if not rope_scaling or not rope_scaling.get("mrope_section"):
            raise ValueError(
                f"openPangu needs rope_scaling.mrope_section; got config "
                f"{type(config).__name__} with rope_scaling={rope_scaling!r}, "
                f"_sgl_mrope_section={getattr(config, '_sgl_mrope_section', 'MISSING')!r}"
            )
        max_position_embeddings = getattr(config, "max_position_embeddings", 32768)
        head_dim = config.hidden_size // config.num_attention_heads
        self.self_attn = OpenPanguAttention(
            hidden_size=self.hidden_size,
            num_heads=config.num_attention_heads,
            num_kv_heads=config.num_key_value_heads,
            head_dim=head_dim,
            layer_id=layer_id,
            rope_theta=rope_theta,
            rope_scaling=rope_scaling,
            max_position_embeddings=max_position_embeddings,
            quant_config=quant_config,
            prefix=add_prefix("self_attn", prefix),
        )
        self.mlp = Qwen2MLP(
            hidden_size=self.hidden_size,
            intermediate_size=config.intermediate_size,
            hidden_act=config.hidden_act,
            quant_config=quant_config,
            prefix=add_prefix("mlp", prefix),
            reduce_results=False,
        )
        self.input_layernorm = RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.post_attention_layernorm = RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.input_layernorm.fuse_input_quant(self.self_attn.qkv_proj)
        self.post_attention_layernorm.fuse_input_quant(self.mlp.gate_up_proj)
        attn, ffn = self.stage_facts(config, layer_id)
        self.attn_boundary, self.ffn_boundary = append_stages(
            (attn, self.input_layernorm),
            (ffn, self.post_attention_layernorm),
        )

    @classmethod
    def _attn_readout(cls, layer_id: int):
        from sglang.srt.layers.layer_boundary.residual.add_norm import NORM_QUANT_READOUT

        return NORM_QUANT_READOUT


class OpenPanguProjector(nn.Module):
    """``silu + Linear(3584 -> 4096)``, named ``merger.fc1`` for the checkpoint."""

    def __init__(self, in_dim: int = 3584, out_dim: int = 4096):
        super().__init__()
        self.merger = nn.Module()
        self.merger.fc1 = nn.Linear(in_dim, out_dim, bias=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.merger.fc1(torch.nn.functional.silu(x))


def _raw_text_config(config):
    """The decoder settings, from the parsed config and the file it came from.

    transformers 5 rewrites nested rope keys when it parses the checkpoint, so
    the file is consulted as well and its values win for the rope entries.
    """
    import json
    import os

    merged = {}
    tc = getattr(config, "text_config", None)
    if isinstance(tc, dict):
        merged.update(tc)
    elif tc is not None and hasattr(tc, "to_dict"):
        merged.update(tc.to_dict())

    path = getattr(config, "_name_or_path", None)
    if path:
        p = os.path.join(path, "config.json")
        if os.path.exists(p):
            with open(p) as f:
                disk = json.load(f).get("text_config") or {}
            for key in ("rope_theta", "rope_scaling", "rope_parameters",
                        "vocab_size", "num_hidden_layers",
                        "max_position_embeddings"):
                if key in disk:
                    merged[key] = disk[key]
    return merged


def _build_text_config(config, outer=None):
    """The checkpoint keeps the decoder settings under ``text_config``."""
    from transformers.models.qwen2.configuration_qwen2 import Qwen2Config

    tc = _raw_text_config(config)
    if not tc:
        return config
    if not isinstance(tc, dict):
        tc = tc.to_dict() if hasattr(tc, "to_dict") else dict(vars(tc))
    fields = {
        "vocab_size", "hidden_size", "intermediate_size", "num_hidden_layers",
        "num_attention_heads", "num_key_value_heads", "hidden_act",
        "max_position_embeddings", "rms_norm_eps", "rope_theta", "rope_scaling",
        "attention_dropout", "tie_word_embeddings", "bos_token_id", "eos_token_id",
    }
    kwargs = {k: v for k, v in tc.items() if k in fields}
    cfg = Qwen2Config(**kwargs)
    # transformers >=5 folds rope_scaling into `rope_parameters` and drops the
    # mrope keys, so pin the raw dict where the rotary reads it. Newer
    # checkpoints only carry `rope_parameters` in config.json.
    raw_rope = tc.get("rope_scaling") or tc.get("rope_parameters")
    if raw_rope is not None:
        cfg.rope_scaling = dict(raw_rope)
        cfg.rope_parameters = dict(raw_rope)
    # transformers 5 rewrites rope_scaling/rope_parameters, and its rewrite
    # drops the mrope keys. Park the raw values where nothing clobbers them.
    cfg._sgl_mrope_section = (raw_rope or {}).get("mrope_section")
    cfg._sgl_rope_theta = tc.get("rope_theta")
    print(
        f"[OP-CFG] rope_theta={cfg._sgl_rope_theta} "
        f"mrope_section={cfg._sgl_mrope_section} "
        f"vocab={kwargs.get('vocab_size')} layers={kwargs.get('num_hidden_layers')}",
        flush=True,
    )
    return cfg


def _build_vision_config(config):
    from types import SimpleNamespace

    vc = getattr(config, "vision_config", None)
    if vc is None:
        raise ValueError("the openPangu checkpoint declares no vision_config")
    if not isinstance(vc, dict):
        vc = vc.to_dict() if hasattr(vc, "to_dict") else dict(vars(vc))
    vc = dict(vc)
    vc.setdefault("in_channels", vc.get("in_chans", 3))
    return SimpleNamespace(**vc)


class DiffusionVLOpenPanguVLForConditionalGeneration(Qwen2ForCausalLM):
    def __init__(self, config, quant_config=None, prefix: str = "") -> None:
        # Build the Qwen2 stack with our decoder layer type.
        nn.Module.__init__(self)
        from sglang.srt.layers.logits_processor import LogitsProcessor
        from sglang.srt.layers.pooler import Pooler, PoolingType
        from sglang.srt.layers.utils import PPMissingLayer
        from sglang.srt.layers.vocab_parallel_embedding import ParallelLMHead
        from sglang.srt.models.qwen2 import Qwen2Model
        from sglang.srt.runtime_context import get_parallel

        self.pp_group = get_parallel().pp_group
        self.hf_config = config
        text_config = _build_text_config(config)
        self.config = text_config
        self.quant_config = quant_config
        self.model = Qwen2Model(
            text_config,
            quant_config=quant_config,
            prefix=add_prefix("model", prefix),
            decoder_layer_type=OpenPanguDecoderLayer,
        )
        # Block diffusion attends bidirectionally inside the block being
        # denoised; across blocks the mask stays causal. ENCODER_ONLY is how
        # SGLang's dLLM path opts a layer into that block mask.
        from sglang.srt.layers.radix_attention import AttentionType

        import os as _os

        if not _os.environ.get("SGLANG_OP_CAUSAL"):
            for layer in self.model.layers:
                layer.self_attn.attn.attn_type = AttentionType.ENCODER_ONLY
        if self.pp_group.is_last_rank:
            if self.pp_group.world_size == 1 and text_config.tie_word_embeddings:
                self.lm_head = self.model.embed_tokens
            else:
                self.lm_head = ParallelLMHead(
                    text_config.vocab_size,
                    text_config.hidden_size,
                    quant_config=quant_config,
                    prefix=add_prefix("lm_head", prefix),
                )
        else:
            self.lm_head = PPMissingLayer()

        self.logits_processor = LogitsProcessor(text_config, return_full_logits=True)
        self.pooler = Pooler(pooling_type=PoolingType.LAST, normalize=True)
        self.capture_aux_hidden_states = False
        self.is_mrope_enabled = True

        # Vision + projector, named exactly as in the checkpoint.
        vision_config = _build_vision_config(config)
        self.model.vision_tower = nn.Module()
        self.model.vision_tower.vision_tower = OpenPanguVisionTransformer(vision_config)
        self.model.mm_projector = OpenPanguProjector(
            getattr(vision_config, "out_hidden_size", 3584), text_config.hidden_size
        )
        self.visual = self.model.vision_tower

    # -- weight loading --------------------------------------------------
    def load_weights(self, weights):
        """Load vision tower + projector directly, then delegate text weights.

        Qwen2ForCausalLM.load_weights has two assumptions that break the
        openPangu checkpoint: it drops any weight whose name contains
        "projector" (our projector lives at ``model.mm_projector.*``), and its
        stacked mapping rewrites ``...mlp.up_proj`` into ``...gate_up_proj``
        which would mis-handle the vision MLP (which has no gate_proj). Both
        silently skipped or mangled the visual weights, so handle those
        prefixes ourselves before handing the text weights to Qwen2.
        """
        from sglang.srt.model_loader.weight_utils import default_weight_loader

        params_dict = dict(self.named_parameters())
        rest = []
        for name, tensor in weights:
            if name.startswith("model.vision_tower.") or name.startswith(
                "model.mm_projector."
            ):
                param = params_dict.get(name)
                if param is None:
                    logger.warning("Parameter %s not found in params_dict", name)
                    continue
                weight_loader = getattr(param, "weight_loader", default_weight_loader)
                weight_loader(param, tensor)
            else:
                rest.append((name, tensor))
        super().load_weights(rest)

    # -- multimodal ------------------------------------------------------
    def _require_vision(self):
        if self.model.vision_tower is None:
            raise ValueError("The checkpoint has no vision tower loaded.")

    def pad_input_ids(self, input_ids, mm_inputs: MultimodalInputs):
        if mm_inputs and mm_inputs.mm_items:
            self._require_vision()
        return pad_mm_tokens(input_ids, mm_inputs)

    def forward(
        self,
        input_ids: torch.Tensor,
        positions: torch.Tensor,
        forward_batch: ForwardBatch,
        input_embeds=None,
        get_embedding: bool = False,
    ):
        # MRoPE positions replace the plain ones for every forward (the dLLM
        # path feeds 3-axis positions computed by the processor).
        if self.is_mrope_enabled:
            positions = forward_batch.mrope_positions

        from sglang.srt.managers.mm_utils import general_mm_embed_routine

        hidden_states = general_mm_embed_routine(
            input_ids=input_ids,
            forward_batch=forward_batch,
            language_model=self.model,
            multimodal_model=self,
            positions=positions,
        )

        # DiffusionVL P1: a canvas prefill encodes whole prompt blocks for KV
        # only; its logits are unused, so skip the lm_head (a 16k-token canvas
        # would otherwise materialize gigabytes of logits). Mirrors
        # DiffusionGemma's separate context pass.
        if getattr(forward_batch, "dllm_prefill_canvas", False):
            return None

        if get_embedding:
            return self.pooler(hidden_states, forward_batch)

        import os

        if os.environ.get("SGLANG_OP_DEBUG_TOPK") and getattr(
            self, "_dbg_shape_count", 0
        ) < 40:
            try:
                info = {
                    "n": int(input_ids.shape[0]),
                    "prefix": [int(x) for x in forward_batch.extend_prefix_lens_cpu],
                    "extend": [int(x) for x in forward_batch.extend_seq_lens_cpu],
                    "head6": input_ids[:6].tolist(),
                    "tail4": input_ids[-4:].tolist(),
                }
                # Logits of every row (block-mask check on the prompt chunk).
                if int(forward_batch.extend_prefix_lens_cpu[0]) == 20:
                    w = getattr(self, "_dbg_lm_w", None)
                    if w is None:
                        w = self.lm_head.weight.float().clone()
                        self._dbg_lm_w = w
                    lg = torch.nn.functional.linear(
                        hidden_states[-4:].float(), w
                    )
                    t = torch.topk(lg, 5, dim=-1)
                    info["rows_top5"] = t.indices.tolist()
                    info["rows_logits"] = [
                        [round(float(x), 3) for x in row] for row in t.values
                    ]
                print("[OP-FWD] " + json.dumps(info), flush=True)
            except Exception as exc:
                print(f"[OP-FWD] failed: {exc}", flush=True)
            self._dbg_shape_count = getattr(self, "_dbg_shape_count", 0) + 1

        if (
            os.environ.get("SGLANG_OP_DEBUG_TOPK")
            and getattr(self, "_dbg_topk_count", 0) < 40
            and int((input_ids[-4:] == 46014).sum()) > 0
        ):
            try:
                tail = hidden_states[-4:].float()
                w = getattr(self, "_dbg_lm_w", None)
                if w is None:
                    w = self.lm_head.weight.float().clone()
                    self._dbg_lm_w = w
                lg = torch.nn.functional.linear(tail, w)
                top = torch.topk(lg.float(), 5, dim=-1)
                print(
                    "[OP-TOPK] " + json.dumps({
                        "n": int(hidden_states.shape[0]),
                        "in4": input_ids[-4:].tolist(),
                        "pos": (
                            positions[:, -4:].tolist()
                            if positions is not None and positions.dim() == 2
                            else None
                        ),
                        "ids": top.indices.tolist(),
                        "logits": [[round(float(x), 3) for x in row] for row in top.values],
                    }),
                    flush=True,
                )
            except Exception as exc:  # never break a request for a probe
                print(f"[OP-TOPK] failed: {exc}", flush=True)
            self._dbg_topk_count = getattr(self, "_dbg_topk_count", 0) + 1

        return self.logits_processor(
            input_ids, hidden_states, self.lm_head, forward_batch
        )

    @torch.no_grad()
    def get_image_feature(self, items) -> torch.Tensor:
        self._require_vision()
        device = next(self.model.vision_tower.parameters()).device
        dtype = next(self.model.vision_tower.parameters()).dtype
        pixel_values = torch.cat([item.feature for item in items], dim=0)
        grid_thw = torch.cat([item.image_grid_thw for item in items], dim=0)
        pixel_values = pixel_values.to(device=device, dtype=dtype)
        grid_thw = grid_thw.to(device=device)
        # openPangu's processor emits RAW 0-255 packed patches; the HF model
        # (get_image_features / DiffusionVLOpenPanguVLVisionTower.forward)
        # does rescale 1/255 + CLIP normalize model-side before the patch
        # embed. Mirror that here (mean/std * 255 is the fused form used by
        # imageprocessor_openpangu_vl.rescale_and_normalize).
        vt = self.model.vision_tower.vision_tower
        p = vt.patch_embed.patch_size
        c = vt.patch_embed.in_channels
        n = pixel_values.shape[0]
        mean = torch.tensor(
            [0.48145466, 0.4578275, 0.40821073],
            device=device, dtype=torch.float32,
        ).view(1, c, 1, 1) * 255.0
        std = torch.tensor(
            [0.26862954, 0.26130258, 0.27577711],
            device=device, dtype=torch.float32,
        ).view(1, c, 1, 1) * 255.0
        pixel_values = pixel_values.reshape(n, c, p, p)
        pixel_values = ((pixel_values.float() - mean) / std).to(dtype)
        pixel_values = pixel_values.reshape(n, c * p * p)
        features = vt(pixel_values, grid_thw)
        return self.model.mm_projector(features.to(dtype))

    def get_video_feature(self, items) -> torch.Tensor:
        raise NotImplementedError("openPangu video input is not wired yet.")

    def get_input_embeddings(self):
        return self.model.embed_tokens


# Name matching the checkpoint's `architectures` entry, used by the registry.
EntryClass = DiffusionVLOpenPanguVLForConditionalGeneration
OpenPanguForConditionalGeneration = DiffusionVLOpenPanguVLForConditionalGeneration
