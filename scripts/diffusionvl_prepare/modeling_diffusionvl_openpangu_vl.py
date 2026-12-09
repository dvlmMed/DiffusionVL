# coding=utf-8
# Copyright 2025 The HustVL Team and The HuggingFace Inc. team. All rights reserved.
#
# This code is based on openPangu-VL, LLaDA-V, and Block Diffusion. It has been
# modified to create DiffusionVL.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""DiffusionVL-openPanguVL model: self-contained inference implementation.

Single module with no dependency on the `llava` package, so a checkpoint can be
loaded with `AutoModelForCausalLM.from_pretrained(..., trust_remote_code=True)`.
It contains ONLY the inference path (generate / generate_with_bd3lm /
prepare_inputs_labels_for_multimodal / forward for eval loss). Training-only
logic (noise scheduling, block_diff_mask, the BD3-LM loss) is not included.

The openPangu-VL backbone (text model, vision transformer, projection) comes
from the vendored runtime files shipped next to this one by
`add_self_contained_to_ckpt.py`:

  configuration_openpangu_vl.py   modeling_openpangu_embedded.py
  modeling_openpangu_vl.py        imageprocessor_openpangu_vl.py

openPangu-VL specifics handled here (vs. the Qwen3-VL variant):
  * no QK-norm, biased q/k/v/o projections;
  * interleaved MRoPE [10, 27, 27] baked into cos/sin by the rotary module;
  * no DeepStack: the whole visual fusion lives in the vision tower + projector;
  * images arrive as raw packed patches and are normalised model-side.
"""

from typing import Callable, Optional

import torch
import torch.nn as nn
import torch.nn.functional as F

from transformers import AutoConfig, AutoModelForCausalLM
from transformers.cache_utils import Cache, DynamicCache
from transformers.modeling_outputs import BaseModelOutputWithPast, CausalLMOutputWithPast
from transformers.modeling_utils import ALL_ATTENTION_FUNCTIONS
from transformers.utils import logging

from .configuration_diffusionvl_openpangu_vl import DiffusionVLOpenPanguVLConfig
from .configuration_openpangu_vl import OpenPanguVLVisionConfig
from .imageprocessor_openpangu_vl import rescale_and_normalize
from .modeling_openpangu_embedded import (
    PanguEmbeddedAttention,
    PanguEmbeddedPreTrainedModel,
    apply_rotary_pos_emb,
    eager_attention_forward,
)
from .modeling_openpangu_vl import (
    OpenPanguVisionRotaryEmbedding,
    OpenPanguVisionTransformerPretrainedModel,
    OpenPanguVLRotaryEmbedding,
    OpenPanguVLTextModel,
    ProjectionSingle,
)

logger = logging.get_logger(__name__)

# --- Constants (inlined from llava.constants) ---
IGNORE_INDEX = -100
IMAGE_TOKEN_INDEX = -200
DEFAULT_IMAGE_TOKEN = "<image>"



def rank0_print(*args):
    """Print only on rank 0 (inlined from llava.utils)."""
    if not torch.distributed.is_initialized() or torch.distributed.get_rank() == 0:
        print(*args)


def build_openpangu_mrope_position_ids(
    attention_mask,
    visual_spans,
    visual_grids,
    spatial_merge_size,
):
    """Build native openPangu-VL 3D MRoPE ids for an expanded multimodal sequence.

    Text tokens advance all three axes together. An image occupies a
    (t, h/merge, w/merge) mesh starting at the current position; the next text
    token resumes at `start + max(grid_h, grid_w)`. This is the same recipe as
    Qwen3-VL's `get_rope_index` (checked against the native openPangu-VL
    implementation for single and multi-image T=1 inputs).
    """
    if attention_mask is None or attention_mask.dim() != 2:
        raise ValueError("openPangu-VL MRoPE requires a 2D attention mask")
    if spatial_merge_size <= 0:
        raise ValueError(f"spatial_merge_size must be positive, got {spatial_merge_size}")

    batch_size, padded_length = attention_mask.shape
    device = attention_mask.device
    position_ids = torch.zeros((3, batch_size, padded_length), dtype=torch.long, device=device)
    for batch_idx in range(batch_size):
        spans = visual_spans[batch_idx]
        grids = visual_grids[batch_idx]
        if len(spans) != len(grids):
            raise ValueError(
                f"openPangu-VL visual span/grid mismatch for sample {batch_idx}: "
                f"{len(spans)} spans vs {len(grids)} grids"
            )

        valid_mask = attention_mask[batch_idx].bool()
        valid_length = int(valid_mask.sum().item())
        sample_positions = []
        cursor = 0
        current_pos = 0
        for (span_start, span_end), grid_thw in zip(spans, grids):
            span_start = min(int(span_start), valid_length)
            span_end = min(int(span_end), valid_length)
            if span_start < cursor or span_end < span_start:
                raise ValueError(
                    f"Invalid openPangu-VL visual span {(span_start, span_end)} for sample {batch_idx}"
                )

            text_length = span_start - cursor
            if text_length:
                text_pos = torch.arange(current_pos, current_pos + text_length, dtype=torch.long, device=device)
                sample_positions.append(text_pos.unsqueeze(0).expand(3, -1))
                current_pos += text_length

            visual_length = span_end - span_start
            if visual_length:
                grid = torch.as_tensor(grid_thw, device=device)
                grid_t = int(grid[0].item())
                grid_h = int(grid[1].item()) // spatial_merge_size
                grid_w = int(grid[2].item()) // spatial_merge_size
                expected_visual_length = grid_t * grid_h * grid_w
                if visual_length > expected_visual_length:
                    raise ValueError(
                        f"openPangu-VL visual span length {visual_length} exceeds grid-derived "
                        f"length {expected_visual_length} for sample {batch_idx}"
                    )

                temporal = torch.arange(grid_t, device=device)
                height = torch.arange(grid_h, device=device) + current_pos
                width = torch.arange(grid_w, device=device) + current_pos
                t_grid, h_grid, w_grid = torch.meshgrid(temporal, height, width, indexing="ij")
                vision_pos = torch.stack([t_grid, h_grid, w_grid], dim=0).reshape(3, -1)
                vision_pos[0] += current_pos
                sample_positions.append(vision_pos[:, :visual_length])
                current_pos += max(grid_h, grid_w)
            cursor = span_end

        trailing_text_length = valid_length - cursor
        if trailing_text_length:
            text_pos = torch.arange(current_pos, current_pos + trailing_text_length, dtype=torch.long, device=device)
            sample_positions.append(text_pos.unsqueeze(0).expand(3, -1))

        sample_position_ids = (
            torch.cat(sample_positions, dim=1)
            if sample_positions
            else torch.empty((3, 0), dtype=torch.long, device=device)
        )
        if sample_position_ids.shape[1] != valid_length:
            raise ValueError(
                f"openPangu-VL MRoPE length mismatch for sample {batch_idx}: "
                f"built {sample_position_ids.shape[1]}, expected {valid_length}"
            )
        position_ids[:, batch_idx, valid_mask] = sample_position_ids
    return position_ids


# ============================================================
# Vision tower + projector
#
# Submodule names are chosen to reproduce the merged checkpoint layout:
#   model.vision_tower.vision_tower.*   (backbone)
#   model.mm_projector.merger.fc1.*     (silu + Linear(3584 -> 4096, bias))
# so a plain from_pretrained() fills them from the main shards.
# ============================================================

class DiffusionVLOpenPanguVLVisionTower(nn.Module):
    """openPangu-VL vision backbone behind the raw-patch preprocessing.

    The backbone does the whole visual fusion itself (blocks -1/-3 -> two patch
    mergers -> sum -> un-shuffle) and returns (merged_seq, out_hidden_size).
    """

    # Image mean/std of the original get_image_features (CLIP statistics).
    IMAGE_MEAN = (0.48145466, 0.4578275, 0.40821073)
    IMAGE_STD = (0.26862954, 0.26130258, 0.27577711)

    def __init__(self, config):
        super().__init__()
        self._config = config
        self.vision_tower = OpenPanguVisionTransformerPretrainedModel(config)

    def forward(self, hidden_states: torch.Tensor, grid_thw: torch.Tensor, **kwargs):
        """Run the visual stack on raw packed patches.

        Args:
            hidden_states: (num_patches, C*P*P) RAW 0-255 patches, as emitted by
                `OpenPanguVLImageProcessor`.
            grid_thw: (num_images, 3) grid of temporal/height/width patches.
        """
        # Model-side preprocessing, exactly as the original get_image_features:
        # cast to the backbone dtype, view each patch as (C, P, P), fused
        # rescale+normalize, flatten back. The patch embedding then duplicates
        # each channel plane across the temporal axis (588 -> 1176).
        param_dtype = self.vision_tower.blocks[0].norm1.weight.dtype
        hidden_states = hidden_states.to(dtype=param_dtype)
        n = hidden_states.shape[0]
        p = self._config.patch_size
        c = self._config.in_channels
        hidden_states = hidden_states.reshape(n, c, p, p)
        hidden_states = rescale_and_normalize(
            hidden_states,
            do_rescale=True,
            rescale_factor=1.0 / 255.0,
            do_normalize=True,
            image_mean=list(self.IMAGE_MEAN),
            image_std=list(self.IMAGE_STD),
        )
        hidden_states = hidden_states.reshape(n, c * p * p)
        return self.vision_tower(hidden_states, grid_thw=grid_thw)

    @property
    def dtype(self):
        return self.vision_tower.dtype

    @property
    def device(self):
        return self.vision_tower.device

    @property
    def hidden_size(self):
        return self._config.out_hidden_size

    @property
    def spatial_merge_size(self):
        return self._config.spatial_merge_size


class DiffusionVLOpenPanguVLProjector(nn.Module):
    """openPangu-VL `visual.vision_projection`: silu + Linear(3584 -> LM hidden)."""

    def __init__(self, vision_config, lm_hidden_size):
        super().__init__()
        self.merger = ProjectionSingle(vision_config.out_hidden_size, lm_hidden_size)

    def forward(self, features):
        if isinstance(features, tuple):
            features = features[0]
        return self.merger(features)


# ============================================================
# Attention (non-causal for BD3-LM, with KV-cache store_kv hook)
# ============================================================

class DiffusionVLOpenPanguVLAttention(PanguEmbeddedAttention):
    """Non-causal attention with a KV-cache `store_kv` hook for block diffusion.

    Inherits openPangu's biased q/k/v/o projections (no QK-norm).
    """

    def __init__(self, config, *args, **kwargs):
        super().__init__(config, *args, **kwargs)
        self.is_causal = False

    def forward(
        self,
        hidden_states: torch.Tensor,
        attention_mask: Optional[torch.Tensor] = None,
        position_ids: Optional[torch.LongTensor] = None,
        past_key_values: Optional[Cache] = None,
        output_attentions: bool = False,
        use_cache: bool = False,
        cache_position: Optional[torch.LongTensor] = None,
        position_embeddings: Optional[tuple] = None,
        **kwargs,
    ):
        store_kv = kwargs.pop("store_kv", True)
        flash_attn_kwargs = kwargs

        input_shape = hidden_states.shape[:-1]
        hidden_shape = (*input_shape, -1, self.head_dim)

        query_states = self.q_proj(hidden_states).view(hidden_shape).transpose(1, 2)
        key_states = self.k_proj(hidden_states).view(hidden_shape).transpose(1, 2)
        value_states = self.v_proj(hidden_states).view(hidden_shape).transpose(1, 2)

        # The interleaved MRoPE permutation is baked into cos/sin by
        # OpenPanguVLRotaryEmbedding, so the plain apply is correct here.
        cos, sin = position_embeddings
        query_states, key_states = apply_rotary_pos_emb(query_states, key_states, cos, sin)

        if past_key_values is not None:
            if store_kv:
                cache_kwargs = {"sin": sin, "cos": cos, "cache_position": cache_position}
                key_states, value_states = past_key_values.update(
                    key_states, value_states, self.layer_idx, cache_kwargs
                )
            else:
                # Read the cached KV without updating it (block re-evaluation).
                # transformers >= 5.x DynamicCache exposes .layers[idx].keys/.values.
                _layers = getattr(past_key_values, "layers", None)
                if _layers is not None and self.layer_idx < len(_layers):
                    layer_cache = _layers[self.layer_idx]
                    past_key_states = getattr(layer_cache, "keys", getattr(layer_cache, "key_cache", None))
                    past_value_states = getattr(layer_cache, "values", getattr(layer_cache, "value_cache", None))
                    if past_key_states is not None and past_key_states.numel() > 0:
                        key_states = torch.cat([past_key_states, key_states], dim=2)
                        value_states = torch.cat([past_value_states, value_states], dim=2)

        attention_interface: Callable = eager_attention_forward
        if self.config._attn_implementation != "eager":
            attention_interface = ALL_ATTENTION_FUNCTIONS[self.config._attn_implementation]
        attn_output, attn_weights = attention_interface(
            self,
            query_states,
            key_states,
            value_states,
            attention_mask,
            dropout=0.0 if not self.training else self.attention_dropout,
            scaling=self.scaling,
            **flash_attn_kwargs,
        )
        attn_output = attn_output.reshape(*input_shape, -1).contiguous()
        attn_output = self.o_proj(attn_output)
        return attn_output, attn_weights


# ============================================================
# Text model (dict attention mask, store_kv plumbing; no DeepStack)
# ============================================================

class DiffusionVLOpenPanguVLTextModel(OpenPanguVLTextModel):
    """openPangu-VL text model with non-causal attention for block diffusion."""

    def __init__(self, config):
        super().__init__(config)
        # Swap in the diffusion attention, preserving layer_idx.
        for layer in self.layers:
            original_layer_idx = layer.self_attn.layer_idx
            layer.self_attn = DiffusionVLOpenPanguVLAttention(config, layer_idx=original_layer_idx)
        # openPangu has no sliding-window layers.
        self.has_sliding_layers = False

    def forward(
        self,
        input_ids=None,
        attention_mask=None,
        position_ids=None,
        past_key_values=None,
        inputs_embeds=None,
        use_cache=None,
        output_attentions=None,
        output_hidden_states=None,
        return_dict=None,
        cache_position=None,
        store_kv=False,
        **kwargs,
    ):
        output_attentions = output_attentions if output_attentions is not None else self.config.output_attentions
        output_hidden_states = output_hidden_states if output_hidden_states is not None else self.config.output_hidden_states
        use_cache = use_cache if use_cache is not None else self.config.use_cache
        return_dict = return_dict if return_dict is not None else self.config.use_return_dict

        kwargs["store_kv"] = store_kv

        if (input_ids is None) ^ (inputs_embeds is not None):
            raise ValueError("You must specify exactly one of input_ids or inputs_embeds")

        if use_cache and past_key_values is None and not torch.jit.is_tracing():
            past_key_values = DynamicCache(config=self.config)

        if inputs_embeds is None:
            inputs_embeds = self.embed_tokens(input_ids)

        if cache_position is None:
            past_seen_tokens = past_key_values.get_seq_length() if past_key_values is not None else 0
            cache_position = torch.arange(
                past_seen_tokens, past_seen_tokens + inputs_embeds.shape[1], device=inputs_embeds.device
            )

        # The hard coded `3` is temporal / height / width (MRoPE).
        if position_ids is None:
            position_ids = cache_position.view(1, 1, -1).expand(3, inputs_embeds.shape[0], -1)
        if position_ids.ndim == 1:
            position_ids = position_ids.unsqueeze(0).expand(inputs_embeds.shape[0], -1)
        if position_ids.ndim == 2:
            position_ids = position_ids[None, ...].expand(3, position_ids.shape[0], -1)
        text_position_ids = position_ids[0]

        if not isinstance(attention_mask, dict):
            causal_mask_mapping = {
                "full_attention": attention_mask,
                "sliding_attention": attention_mask if self.has_sliding_layers else None,
            }
        else:
            causal_mask_mapping = attention_mask

        hidden_states = inputs_embeds
        position_embeddings = self.rotary_emb(hidden_states, position_ids)

        all_hidden_states = () if output_hidden_states else None
        all_self_attns = () if output_attentions else None

        for decoder_layer in self.layers:
            if output_hidden_states:
                all_hidden_states += (hidden_states,)

            layer_outputs = decoder_layer(
                hidden_states,
                attention_mask=causal_mask_mapping["full_attention"],
                position_ids=text_position_ids,
                past_key_values=past_key_values,
                use_cache=use_cache,
                cache_position=cache_position,
                position_embeddings=position_embeddings,
                **kwargs,
            )
            hidden_states = layer_outputs[0]
            if output_attentions:
                all_self_attns += (layer_outputs[1],)

        hidden_states = self.norm(hidden_states)
        if output_hidden_states:
            all_hidden_states += (hidden_states,)

        if not return_dict:
            return tuple(v for v in [hidden_states, past_key_values, all_hidden_states, all_self_attns] if v is not None)
        return BaseModelOutputWithPast(
            last_hidden_state=hidden_states,
            past_key_values=past_key_values,
            hidden_states=all_hidden_states,
            attentions=all_self_attns,
        )


# ============================================================
# Inner model (text model + vision_tower + mm_projector)
# ============================================================

class DiffusionVLOpenPanguVLModel(DiffusionVLOpenPanguVLTextModel):
    """Text model with the visual stack attached as ordinary submodules.

    They are built unconditionally so a merged checkpoint
    (model.vision_tower.vision_tower.*, model.mm_projector.merger.*) loads
    through the standard from_pretrained() key matching.
    """

    def __init__(self, config):
        super().__init__(config)
        vision_cfg = config.vision_config
        if isinstance(vision_cfg, dict):
            vision_cfg = OpenPanguVLVisionConfig(**vision_cfg)
        self.vision_tower = DiffusionVLOpenPanguVLVisionTower(vision_cfg)
        self.mm_projector = DiffusionVLOpenPanguVLProjector(vision_cfg, config.hidden_size)

    def get_vision_tower(self):
        return self.vision_tower

    def encode_images(self, images, image_grid_thw=None):
        if image_grid_thw is None:
            raise ValueError("`image_grid_thw` is required for the openPangu-VL vision tower.")
        return self.vision_tower(images, grid_thw=image_grid_thw)


# ============================================================
# Multimodal input preparation (LLaVA-style splice, no DeepStack)
# ============================================================

def prepare_inputs_labels_for_multimodal(
    model_self,
    input_ids,
    position_ids,
    attention_mask,
    past_key_values,
    labels,
    images,
    modalities=None,
    image_sizes=None,
    image_grid_thws=None,
):
    """Replace every IMAGE_TOKEN_INDEX (-200) in `input_ids` by visual features.

    Returns the 6-tuple (None, position_ids, attention_mask, past_key_values,
    inputs_embeds, labels). `attention_mask` is the *expanded* mask (False at
    right-pad positions) and `position_ids` the (3, B, L) MRoPE ids.
    """
    vision_tower = model_self.get_vision_tower()

    if vision_tower is None or images is None or input_ids.shape[1] == 1:
        return input_ids, position_ids, attention_mask, past_key_values, None, labels

    if torch.is_tensor(images):
        concat_images = images if images.dim() == 2 else images.reshape(-1, images.shape[-1])
    else:
        # A list of per-image patch tensors.
        concat_images = torch.cat([img if img.dim() == 2 else img.unsqueeze(0) for img in images], dim=0)

    if image_grid_thws is None:
        raise ValueError("`image_grid_thws` must be provided together with `images`.")
    image_grid_thw = torch.as_tensor(image_grid_thws, device=model_self.device).reshape(-1, 3)

    image_features_all = model_self.mm_projector(model_self.encode_images(concat_images, image_grid_thw=image_grid_thw))

    spatial_merge_size = vision_tower.spatial_merge_size
    split_sizes = (image_grid_thw.prod(dim=1) // (spatial_merge_size ** 2)).tolist()
    image_features = list(torch.split(image_features_all, split_sizes))

    _attention_mask = attention_mask
    _labels = labels
    if attention_mask is None:
        attention_mask = torch.ones_like(input_ids, dtype=torch.bool)
    else:
        attention_mask = attention_mask.bool()
    if position_ids is None:
        position_ids = torch.arange(0, input_ids.shape[1], dtype=torch.long, device=input_ids.device)
    if labels is None:
        labels = torch.full_like(input_ids, IGNORE_INDEX)

    input_ids = [ids[mask] for ids, mask in zip(input_ids, attention_mask)]
    labels = [lab[mask] for lab, mask in zip(labels, attention_mask)]

    new_input_embeds = []
    new_labels = []
    per_batch_visual_spans = []
    per_batch_visual_grids = []
    cur_image_idx = 0
    for batch_idx, cur_input_ids in enumerate(input_ids):
        num_images = int((cur_input_ids == IMAGE_TOKEN_INDEX).sum())
        visual_spans = []
        batch_visual_grids = []
        if num_images == 0:
            cur_image_features = image_features[min(cur_image_idx, len(image_features) - 1)]
            cur_input_embeds_1 = model_self.embed_tokens(cur_input_ids)
            new_input_embeds.append(torch.cat([cur_input_embeds_1, cur_image_features[0:0]], dim=0))
            new_labels.append(labels[batch_idx])
            cur_image_idx += 1
            per_batch_visual_spans.append(visual_spans)
            per_batch_visual_grids.append(batch_visual_grids)
            continue

        image_token_indices = [-1] + torch.where(cur_input_ids == IMAGE_TOKEN_INDEX)[0].tolist() + [cur_input_ids.shape[0]]
        cur_input_ids_noim = []
        cur_labels = labels[batch_idx]
        cur_labels_noim = []
        for i in range(len(image_token_indices) - 1):
            cur_input_ids_noim.append(cur_input_ids[image_token_indices[i] + 1 : image_token_indices[i + 1]])
            cur_labels_noim.append(cur_labels[image_token_indices[i] + 1 : image_token_indices[i + 1]])
        split_sizes_text = [x.shape[0] for x in cur_labels_noim]
        cur_input_embeds = model_self.embed_tokens(torch.cat(cur_input_ids_noim))
        cur_input_embeds_no_im = torch.split(cur_input_embeds, split_sizes_text, dim=0)
        cur_new_input_embeds = []
        cur_new_labels = []

        running_len = 0
        for i in range(num_images + 1):
            cur_new_input_embeds.append(cur_input_embeds_no_im[i])
            cur_new_labels.append(cur_labels_noim[i])
            running_len += cur_input_embeds_no_im[i].shape[0]
            if i < num_images:
                if cur_image_idx >= len(image_features):
                    raise ValueError(
                        f"The prompt has more <image> placeholders than images ({len(image_features)})."
                    )
                cur_image_features = image_features[cur_image_idx]
                batch_visual_grids.append(image_grid_thw[cur_image_idx])
                cur_image_idx += 1
                cur_new_input_embeds.append(cur_image_features)
                n_vis = cur_image_features.shape[0]
                cur_new_labels.append(torch.full((n_vis,), IGNORE_INDEX, device=cur_labels.device, dtype=cur_labels.dtype))
                visual_spans.append((running_len, running_len + n_vis))
                running_len += n_vis

        cur_new_input_embeds = torch.cat([x.to(model_self.device) for x in cur_new_input_embeds])
        new_input_embeds.append(cur_new_input_embeds)
        new_labels.append(torch.cat(cur_new_labels))
        per_batch_visual_spans.append(visual_spans)
        per_batch_visual_grids.append(batch_visual_grids)

    max_length = getattr(model_self.config, "tokenizer_model_max_length", None) or getattr(model_self.config, "model_max_length", None)
    new_input_embeds = [x[:max_length] for x in new_input_embeds]
    new_labels = [x[:max_length] for x in new_labels]

    max_len = max(x.shape[0] for x in new_input_embeds)
    batch_size = len(new_input_embeds)

    new_input_embeds_padded = []
    new_labels_padded = torch.full((batch_size, max_len), IGNORE_INDEX, dtype=new_labels[0].dtype, device=new_labels[0].device)
    attention_mask = torch.zeros((batch_size, max_len), dtype=torch.bool, device=attention_mask.device)

    left_pad = getattr(model_self.config, "tokenizer_padding_side", "right") == "left"
    for i, (cur_new_embed, cur_new_labels) in enumerate(zip(new_input_embeds, new_labels)):
        cur_len = cur_new_embed.shape[0]
        pad = torch.zeros((max_len - cur_len, cur_new_embed.shape[1]), dtype=cur_new_embed.dtype, device=cur_new_embed.device)
        if left_pad:
            new_input_embeds_padded.append(torch.cat((pad, cur_new_embed), dim=0))
            if cur_len > 0:
                new_labels_padded[i, -cur_len:] = cur_new_labels
                attention_mask[i, -cur_len:] = True
        else:
            new_input_embeds_padded.append(torch.cat((cur_new_embed, pad), dim=0))
            if cur_len > 0:
                new_labels_padded[i, :cur_len] = cur_new_labels
                attention_mask[i, :cur_len] = True

    new_input_embeds = torch.stack(new_input_embeds_padded, dim=0)
    new_labels = None if _labels is None else new_labels_padded
    if _attention_mask is not None:
        attention_mask = attention_mask.to(dtype=_attention_mask.dtype)

    position_ids = build_openpangu_mrope_position_ids(
        attention_mask=attention_mask,
        visual_spans=per_batch_visual_spans,
        visual_grids=per_batch_visual_grids,
        spatial_merge_size=int(spatial_merge_size),
    )
    return None, position_ids, attention_mask, past_key_values, new_input_embeds, new_labels


# ============================================================
# ForConditionalGeneration (main model)
# ============================================================

def _reinit_rope_buffers(model):
    """Recompute the non-persistent `inv_freq` rope buffers.

    They are registered with persistent=False, so a meta-device / low-memory
    `from_pretrained` leaves them as uninitialised memory instead of the values
    computed in __init__. Both rotary modules are rebuilt with their own formula.
    """
    for module in model.modules():
        inv_freq = getattr(module, "inv_freq", None)
        if not isinstance(inv_freq, torch.Tensor):
            continue
        device = inv_freq.device
        if isinstance(module, OpenPanguVLRotaryEmbedding):
            new_inv_freq, attention_scaling = module.rope_init_fn(module.config, device)
            module.inv_freq = new_inv_freq.to(device=device, dtype=torch.float32)
            module.original_inv_freq = module.inv_freq
            module.attention_scaling = attention_scaling
        elif isinstance(module, OpenPanguVisionRotaryEmbedding):
            dim = inv_freq.numel() * 2
            module.inv_freq = 1.0 / (
                10000.0 ** (torch.arange(0, dim, 2, dtype=torch.float32, device=device) / dim)
            )


class DiffusionVLOpenPanguVLPreTrainedModel(PanguEmbeddedPreTrainedModel):
    config_class = DiffusionVLOpenPanguVLConfig
    base_model_prefix = "model"
    _no_split_modules = ["PanguEmbeddedDecoderLayer", "OpenPanguVLVisionBlock"]


class DiffusionVLOpenPanguVLForConditionalGeneration(DiffusionVLOpenPanguVLPreTrainedModel):
    """DiffusionVL-openPanguVL for inference (BD3-LM block-diffusion generation)."""

    def __init__(self, config):
        super().__init__(config)
        self.model = DiffusionVLOpenPanguVLModel(config)
        self.vocab_size = config.vocab_size
        self.lm_head = nn.Linear(config.hidden_size, config.vocab_size, bias=False)
        self.mask_token_id = getattr(config, "mask_token_id", 46014)
        self.block_size = getattr(config, "bd3lm_block_size", 8)
        self.post_init()

    @classmethod
    def from_pretrained(cls, *args, **kwargs):
        loaded = super().from_pretrained(*args, **kwargs)
        # `output_loading_info=True` returns (model, loading_info).
        model = loaded[0] if isinstance(loaded, tuple) else loaded
        _reinit_rope_buffers(model)
        return loaded

    def get_input_embeddings(self):
        return self.model.embed_tokens

    def set_input_embeddings(self, value):
        self.model.embed_tokens = value

    def get_output_embeddings(self):
        return self.lm_head

    def set_output_embeddings(self, new_embeddings):
        self.lm_head = new_embeddings

    def get_model(self):
        return self.model

    def get_vision_tower(self):
        return self.model.get_vision_tower()

    def encode_images(self, images, image_grid_thw=None):
        return self.model.encode_images(images, image_grid_thw=image_grid_thw)

    def forward(
        self,
        input_ids=None,
        attention_mask=None,
        position_ids=None,
        past_key_values=None,
        inputs_embeds=None,
        labels=None,
        use_cache=None,
        output_attentions=None,
        output_hidden_states=None,
        images=None,
        image_grid_thws=None,
        modalities=None,
        return_dict=None,
    ):
        """Plain causal-LM forward (eval loss). No BD3-LM noising."""
        return_dict = return_dict if return_dict is not None else self.config.use_return_dict

        if inputs_embeds is None:
            (_, position_ids, attention_mask, past_key_values, inputs_embeds, labels) = prepare_inputs_labels_for_multimodal(
                self.model, input_ids, position_ids, attention_mask, past_key_values,
                labels, images, modalities=modalities, image_grid_thws=image_grid_thws,
            )

        # The attention layers are non-causal, so hand them an explicit 4D
        # additive causal(+padding) mask instead of the raw 2D one.
        batch_size, seq_len = inputs_embeds.shape[:2]
        device = inputs_embeds.device
        allowed = torch.tril(torch.ones((seq_len, seq_len), dtype=torch.bool, device=device))[None]
        if attention_mask is not None and attention_mask.dim() == 2:
            allowed = allowed & attention_mask.bool()[:, None, :]
        min_value = torch.finfo(inputs_embeds.dtype).min
        mask_4d = torch.zeros(allowed.shape, dtype=inputs_embeds.dtype, device=device)
        mask_4d.masked_fill_(~allowed, min_value)
        mask_4d = mask_4d.unsqueeze(1)

        outputs = self.model(
            inputs_embeds=inputs_embeds,
            attention_mask=mask_4d,
            position_ids=position_ids,
            past_key_values=past_key_values,
            use_cache=use_cache,
            output_attentions=output_attentions,
            output_hidden_states=output_hidden_states,
            return_dict=return_dict,
        )
        logits = self.lm_head(outputs[0]).float()

        loss = None
        if labels is not None:
            shift_logits = logits[..., :-1, :].contiguous()
            shift_labels = labels[..., 1:].contiguous()
            loss = F.cross_entropy(
                shift_logits.view(-1, shift_logits.size(-1)),
                shift_labels.view(-1),
                ignore_index=IGNORE_INDEX,
            )

        if not return_dict:
            output = (logits,) + outputs[1:]
            return ((loss,) + output) if loss is not None else output

        return CausalLMOutputWithPast(
            loss=loss,
            logits=logits,
            past_key_values=outputs.past_key_values,
            hidden_states=outputs.hidden_states,
            attentions=outputs.attentions,
        )

    @torch.no_grad()
    def generate(
        self,
        inputs=None,
        images=None,
        image_sizes=None,
        image_grid_thws=None,
        modalities=None,
        gen_length=256,
        steps=8,
        temperature=0.0,
        **kwargs,
    ):
        """BD3-LM diffusion-based generation."""
        if modalities is None:
            modalities = ["image"]

        position_ids = kwargs.pop("position_ids", None)
        attention_mask = kwargs.pop("attention_mask", None)

        prompt_key_mask = None
        if images is not None:
            (_, position_ids, expanded_attention_mask, _, inputs_embeds, _) = prepare_inputs_labels_for_multimodal(
                self.model, inputs, position_ids, attention_mask, None, None,
                images, modalities=modalities, image_grid_thws=image_grid_thws,
            )
            # Per-row validity of the padded prompt positions (False at pads), in
            # expanded (post vision-splice) coordinates.
            prompt_key_mask = expanded_attention_mask
        else:
            inputs_embeds = self.get_input_embeddings()(inputs)
            if attention_mask is not None:
                prompt_key_mask = attention_mask.bool()

        kwargs.pop("input_ids", None)
        return self.generate_with_bd3lm(
            inputs_embeds=inputs_embeds,
            position_ids=position_ids,
            prompt_key_mask=prompt_key_mask,
            gen_length=gen_length,
            steps=steps,
            temperature=temperature,
            **kwargs,
        )

    @torch.no_grad()
    def generate_with_bd3lm(
        self,
        inputs_embeds,
        gen_length=256,
        steps=8,
        temperature=0.0,
        position_ids=None,
        prompt_key_mask=None,
        **kwargs,
    ):
        """BD3-LM block-diffusion generation with a KV cache.

        The prompt's complete blocks are prefilled into the cache; every
        following block is denoised with `store_kv=False` and committed once with
        `store_kv=True`. Supports `low_confidence_static` / `low_confidence_dynamic`.
        """
        device = inputs_embeds.device
        batch_size = inputs_embeds.shape[0]
        prompt_len = inputs_embeds.shape[1]
        block_size = self.block_size
        mask_id = self.mask_token_id

        is_full_diffusion_ablation = block_size >= (prompt_len + gen_length)
        if is_full_diffusion_ablation:
            rank0_print("Full-Diffusion ablation mode enabled.")
            total_length = prompt_len + gen_length
            num_blocks = 1
        else:
            num_blocks = (prompt_len + gen_length + block_size - 1) // block_size
            total_length = num_blocks * block_size

        x_ids = torch.full((batch_size, total_length), mask_id, dtype=torch.long, device=device)
        mask_embed = self.get_input_embeddings()(torch.tensor([mask_id], device=device))
        x_embeds = mask_embed.repeat(batch_size, total_length, 1)
        x_embeds[:, :prompt_len] = inputs_embeds.clone()

        prompt_logits = self.lm_head(inputs_embeds)
        x_ids[:, :prompt_len] = torch.argmax(prompt_logits, dim=-1)

        block_mask = torch.tril(torch.ones(num_blocks, num_blocks, device=device)).to(inputs_embeds.dtype)
        block_diffusion_mask_bool = block_mask.repeat_interleave(block_size, dim=0).repeat_interleave(block_size, dim=1).unsqueeze(0)
        block_diffusion_mask = block_diffusion_mask_bool.unsqueeze(1)
        block_diffusion_mask = torch.where(block_diffusion_mask == 0., torch.full_like(block_diffusion_mask, float("-inf")), 0.)
        if is_full_diffusion_ablation:
            block_diffusion_mask = block_diffusion_mask[:, :, :total_length, :total_length]

        # Padded prompts: mask pad columns out of every attention mask so each
        # valid row is conditioned exactly as it would be unpadded. All-ones (or
        # absent) masks skip this entirely and keep the unpadded math untouched.
        key_bias = None
        if prompt_key_mask is not None:
            key_valid = prompt_key_mask.to(device=device, dtype=torch.bool)
            if key_valid.shape != (batch_size, prompt_len):
                raise ValueError(
                    f"prompt_key_mask shape {tuple(key_valid.shape)} does not match "
                    f"batch ({batch_size}, {prompt_len})"
                )
            if not bool(key_valid.all()):
                valid_full = torch.cat(
                    [key_valid, torch.ones((batch_size, total_length - prompt_len), dtype=torch.bool, device=device)],
                    dim=1,
                )
                key_bias = torch.where(
                    valid_full,
                    torch.zeros((), dtype=inputs_embeds.dtype, device=device),
                    torch.full((), float("-inf"), dtype=inputs_embeds.dtype, device=device),
                )[:, None, None, :]

        if position_ids is None:
            position_ids = torch.arange(total_length, device=device).unsqueeze(0).expand(batch_size, -1)
        else:
            position_ids = position_ids.to(device=device, dtype=torch.long)
            if position_ids.shape[-1] != prompt_len:
                raise ValueError(
                    f"Prompt position_ids length {position_ids.shape[-1]} does not match prompt length {prompt_len}"
                )
            generation_length = total_length - prompt_len
            if position_ids.ndim == 3:
                if position_ids.shape[:2] != (3, batch_size):
                    raise ValueError(
                        "openPangu-VL MRoPE position_ids must have shape "
                        f"(3, {batch_size}, {prompt_len}), got {tuple(position_ids.shape)}"
                    )
                next_position = position_ids.amax(dim=(0, 2)) + 1
                generated_positions = next_position[:, None] + torch.arange(generation_length, device=device)[None, :]
                generated_positions = generated_positions.unsqueeze(0).expand(3, -1, -1)
                position_ids = torch.cat([position_ids, generated_positions], dim=-1)
            elif position_ids.ndim == 2:
                if position_ids.shape[0] != batch_size:
                    raise ValueError(f"Expected position_ids batch {batch_size}, got {position_ids.shape[0]}")
                next_position = position_ids.amax(dim=1) + 1
                generated_positions = next_position[:, None] + torch.arange(generation_length, device=device)[None, :]
                position_ids = torch.cat([position_ids, generated_positions], dim=-1)
            else:
                raise ValueError(f"Expected 2D or 3D position_ids, got {position_ids.ndim}D")

        prefill_blocks = prompt_len // block_size
        prefill_length = prefill_blocks * block_size

        past_key_values = DynamicCache()
        if prefill_length > 0:
            prefill_mask = block_diffusion_mask[:, :, :prefill_length, :prefill_length]
            if key_bias is not None:
                prefill_mask = prefill_mask + key_bias[:, :, :, :prefill_length]
            prefill_outputs = self.model(
                inputs_embeds=x_embeds[:, :prefill_length],
                attention_mask={"full_attention": prefill_mask, "sliding_attention": prefill_mask},
                position_ids=position_ids[..., :prefill_length],
                past_key_values=past_key_values,
                use_cache=True,
                store_kv=True,
            )
            past_key_values = prefill_outputs.past_key_values

        num_transfer_tokens = self._get_num_transfer_tokens(block_size, steps)
        eos_token_ids = self._normalize_eos_token_ids(
            kwargs.get("eos_token_id", getattr(self.config, "eos_token_id", 45892))
        )

        for block_idx in range(prefill_blocks, num_blocks):
            block_start = block_idx * block_size
            block_end = block_start + block_size

            cur_block_embeds = x_embeds[:, block_start:block_end].clone()
            cur_block_ids = x_ids[:, block_start:block_end]

            cur_mask = block_diffusion_mask[:, :, block_start:block_end, :block_end]
            if key_bias is not None:
                cur_mask = cur_mask + key_bias[:, :, :, :block_end]
            cur_pos_ids = position_ids[..., block_start:block_end]
            model_mask = {"full_attention": cur_mask, "sliding_attention": cur_mask}

            for step in range(steps + 1):
                is_mask = torch.all(torch.abs(cur_block_embeds - mask_embed) < 1e-5, dim=-1)
                if not is_mask.any():
                    # Fully denoised: commit this block's KV once.
                    _ = self.model(
                        inputs_embeds=cur_block_embeds,
                        attention_mask=model_mask,
                        position_ids=cur_pos_ids,
                        past_key_values=past_key_values,
                        use_cache=True,
                        store_kv=True,
                    )
                    break

                outputs = self.model(
                    inputs_embeds=cur_block_embeds,
                    attention_mask=model_mask,
                    position_ids=cur_pos_ids,
                    past_key_values=past_key_values,
                    use_cache=True,
                    store_kv=False,
                )
                logits = self.lm_head(outputs[0]).float()

                top_k = kwargs.get("top_k", 0)
                top_p = kwargs.get("top_p", 1.0)
                x0, x0_p = self._sample_tokens(logits, temperature=temperature, top_k=top_k, top_p=top_p)
                # With a multi-device `device_map` the lm_head can live on another
                # device than the embeddings; bring the samples back to the device
                # that owns the block state.
                x0 = x0.to(device)
                x0_p = x0_p.to(device)
                remasking_strategy = kwargs.get("remasking_strategy", "low_confidence_static")
                num_to_transfer = num_transfer_tokens[step].item()

                transfer_mask = torch.zeros_like(x0, dtype=torch.bool, device=device)
                if remasking_strategy == "low_confidence_static":
                    confidence = torch.where(is_mask, x0_p, -torch.inf)
                    for j in range(confidence.shape[0]):
                        num_masks = is_mask[j].sum().item()
                        k = min(num_to_transfer, num_masks)
                        if k > 0 and not torch.all(torch.isinf(confidence[j])):
                            _, idx = torch.topk(confidence[j], k)
                            transfer_mask[j, idx] = True
                elif remasking_strategy == "low_confidence_dynamic":
                    confidence_threshold = kwargs.get("confidence_threshold", 0.85)
                    confidence = torch.where(is_mask, x0_p, -torch.inf)
                    for j in range(confidence.shape[0]):
                        high_conf_mask = confidence[j] > confidence_threshold
                        num_high_confidence = high_conf_mask.sum().item()
                        if num_high_confidence >= num_to_transfer:
                            transfer_mask[j] = high_conf_mask
                        else:
                            num_masks = is_mask[j].sum().item()
                            k = min(num_to_transfer, num_masks)
                            if k > 0:
                                _, idx = torch.topk(confidence[j], k)
                                transfer_mask[j, idx] = True
                else:
                    raise ValueError(f"Unknown remasking strategy: {remasking_strategy}")

                cur_block_ids = torch.where(transfer_mask, x0, cur_block_ids)
                x0_embeds = self.get_input_embeddings()(x0)
                cur_block_embeds = torch.where(transfer_mask.unsqueeze(-1), x0_embeds, cur_block_embeds)

            x_embeds[:, block_start:block_end] = cur_block_embeds
            x_ids[:, block_start:block_end] = cur_block_ids

            # Stop once EVERY row has produced an EOS (one finished row must not
            # cut the others short).
            if (
                eos_token_ids
                and block_end > prompt_len
                and bool(self._rows_finished_by_eos(x_ids[:, prompt_len:block_end], eos_token_ids).all())
            ):
                break

        return x_ids[:, prompt_len:prompt_len + gen_length]

    @staticmethod
    def _top_k_logits(logits, k):
        if k <= 0:
            return logits
        values, _ = torch.topk(logits, k)
        min_values = values[..., -1, None]
        return torch.where(logits < min_values, torch.full_like(logits, float("-inf")), logits)

    @staticmethod
    def _top_p_logits(logits, p):
        sorted_logits, sorted_indices = torch.sort(logits, descending=True)
        cumulative_probs = torch.cumsum(F.softmax(sorted_logits, dim=-1), dim=-1)
        sorted_mask = cumulative_probs > p
        sorted_mask[..., 1:] = sorted_mask[..., :-1].clone()
        sorted_mask[..., 0] = False
        mask_indices = torch.scatter(torch.full_like(logits, False, dtype=torch.bool), -1, sorted_indices, sorted_mask)
        return logits.masked_fill(mask_indices, float("-inf"))

    def _sample_tokens(self, logits, temperature=0.0, top_k=0, top_p=1.0):
        orig_shape = logits.shape[:-1]
        vocab_size = logits.shape[-1]
        logits_2d = logits.reshape(-1, vocab_size)

        if temperature == 0:
            token = torch.argmax(logits_2d, dim=-1, keepdim=True)
            token_prob = torch.gather(F.softmax(logits_2d, dim=-1), -1, token)
        else:
            logits_modified = logits_2d.clone()
            if temperature != 1.0:
                logits_modified = logits_modified / temperature
            if top_k > 0:
                logits_modified = self._top_k_logits(logits_modified, top_k)
            if top_p < 1.0:
                logits_modified = self._top_p_logits(logits_modified, top_p)
            probs_modified = F.softmax(logits_modified, dim=-1)
            token = torch.multinomial(probs_modified, num_samples=1)
            token_prob = torch.gather(probs_modified, -1, token)

        return token.view(*orig_shape), token_prob.view(*orig_shape)

    @staticmethod
    def _normalize_eos_token_ids(eos_token_id):
        if eos_token_id is None:
            return []
        raw_ids = list(eos_token_id) if isinstance(eos_token_id, (list, tuple, set)) else [eos_token_id]
        eos_ids = []
        for token_id in raw_ids:
            try:
                value = int(token_id)
            except (TypeError, ValueError):
                continue
            if value >= 0:
                eos_ids.append(value)
        return eos_ids

    @staticmethod
    def _rows_finished_by_eos(token_ids, eos_token_ids):
        finished = torch.zeros(token_ids.shape[0], dtype=torch.bool, device=token_ids.device)
        if not eos_token_ids or token_ids.numel() == 0:
            return finished
        for eos_id in eos_token_ids:
            finished |= (token_ids == eos_id).any(dim=-1)
        return finished

    @staticmethod
    def _get_num_transfer_tokens(block_length, steps):
        if steps == 0:
            return torch.zeros(1, dtype=torch.int64)
        base = block_length // steps
        remainder = block_length % steps
        num_transfer_tokens = torch.zeros(steps + 1, dtype=torch.int64) + base
        num_transfer_tokens[:remainder] += 1
        return num_transfer_tokens


# Register the model
AutoConfig.register("diffusionvl_openpanguvl", DiffusionVLOpenPanguVLConfig)
AutoModelForCausalLM.register(DiffusionVLOpenPanguVLConfig, DiffusionVLOpenPanguVLForConditionalGeneration)

__all__ = [
    "DiffusionVLOpenPanguVLConfig",
    "DiffusionVLOpenPanguVLPreTrainedModel",
    "DiffusionVLOpenPanguVLModel",
    "DiffusionVLOpenPanguVLForConditionalGeneration",
]
