# coding=utf-8
# Copyright 2025 The HustVL Team. All rights reserved.
#
# This code is based on openPangu-VL (vendored under llava/model/openpangu_remote).
# It has been modified to create DiffusionVL.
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

"""openPangu-VL vision tower for DiffusionVL.

Unlike the Qwen3-VL tower (which strips the main merger and collects
DeepStack features), openPangu-VL's whole visual fusion is self-contained
inside `OpenPanguVisionTransformerPretrainedModel.forward`:

  patches -> 26 ViT blocks (window attention, full-attn at [5,12,19,25])
          -> capture blocks -1 and -3 through a shared final_layernorm
          -> two OpenPanguVLPatchMerger heads (merger.0 / merger.1)
          -> SUM of both branches
          -> un-shuffle (argsort of window_index)
          -> output (merged_seq, out_hidden_size=3584)

So this wrapper keeps the backbone whole (merger included) and only owns
weight loading. The separate `vision_projection` (3584 -> LM hidden) lives in
`LlavaOpenPanguProjector` (`openpangu_merger`), mirroring the original
`get_image_features` split where `visual.vision_projection` is applied after
the visual model.

Images arrive as pre-packed patch sequences plus an explicit grid_thw
(`packs_patches = True`), exactly the format the backbone forward consumes.
"""

import os

import torch
from transformers import AutoConfig

from llava.model.openpangu_remote import (
    OpenPanguVisionTransformerPretrainedModel,
    OpenPanguVLVisionConfig,
)
from llava.model.openpangu_remote.imageprocessor_openpangu_vl import (
    OpenPanguVLPatchPacker,
    rescale_and_normalize,
)
from llava.utils import rank0_print

try:
    from safetensors.torch import load_file
except ImportError:
    load_file = None

DEFAULT_MIN_PIXELS = 384 * 384  # 147456
DEFAULT_MAX_PIXELS = 512 * 512  # 262144


class LlavaOpenPanguVisionTower(torch.nn.Module):
    # Images reach this tower as pre-packed patch sequences plus an explicit
    # (T, H, W) grid, not as [B, C, H, W] tensors.
    packs_patches = True

    def __init__(self, vision_tower_path, args, delay_load=False):
        super().__init__()
        self.is_loaded = False
        self.vision_tower_name = vision_tower_path
        self.select_layer = getattr(args, "mm_vision_select_layer", -2)
        self.select_feature = getattr(args, "mm_vision_select_feature", "patch")

        # openPangu-specific patch packer: RAW (un-normalized) float patches of
        # shape (N, C*P*P) with temporal_patch_size=1 and merged-unit-grouped
        # order — byte-for-byte the format the shipped fast processor emits.
        # The fused rescale+normalize is applied model-side (this tower's
        # forward), mirroring the original get_image_features.
        min_pixels = getattr(args, "min_pixels", None)
        if min_pixels is None:
            min_pixels = DEFAULT_MIN_PIXELS
            rank0_print(f"Using default min_pixels: {min_pixels}")
        else:
            rank0_print(f"Using min_pixels: {min_pixels}")

        max_pixels = getattr(args, "max_pixels", None)
        if max_pixels is None:
            max_pixels = DEFAULT_MAX_PIXELS
            rank0_print(f"Using default max_pixels: {max_pixels}")
        else:
            rank0_print(f"Using max_pixels: {max_pixels}")

        self.image_processor = OpenPanguVLPatchPacker(min_pixels=min_pixels, max_pixels=max_pixels)
        self.vision_tower = None

        if hasattr(args, "vision_config") and args.vision_config is not None:
            self._config = args.vision_config
        else:
            cfg = AutoConfig.from_pretrained(vision_tower_path)
            vision_cfg = getattr(cfg, "vision_config", None)
            if isinstance(vision_cfg, dict):
                self._config = OpenPanguVLVisionConfig(**vision_cfg)
            elif vision_cfg is not None:
                self._config = vision_cfg
            else:
                raise ValueError(
                    f"No vision_config found in {vision_tower_path}; the converted "
                    f"DiffusionVL-openPanguVL checkpoint must carry one."
                )

        # Merged-checkpoint layout requirement: build the backbone eagerly so
        # the visual submodules exist before the main state dict is applied.
        if getattr(args, "eager_vision_backbone", False):
            self._build_backbone()

    def _build_backbone(self):
        self.vision_tower = OpenPanguVisionTransformerPretrainedModel(self._config)

    # Key prefix of the visual backbone inside a merged checkpoint.
    MERGED_PREFIX = "model.vision_tower.vision_tower."

    @classmethod
    def _read_visual_state_dict(cls, path):
        """Collect the backbone weights stored under `path`.

        Tried in order: the legacy `vision_tower.safetensors` sidecar (keys
        without a prefix), a single merged `model.safetensors`, then the shards
        listed in `model.safetensors.index.json`. Merged layouts only read the
        tensors under `MERGED_PREFIX` (the main checkpoint is tens of GB) and
        strip the prefix so the keys match the bare backbone module.
        """
        sidecar = os.path.join(path, "vision_tower.safetensors")
        if os.path.exists(sidecar):
            rank0_print(f"Found dedicated vision tower file: {sidecar}")
            return load_file(sidecar, device="cpu")

        from safetensors import safe_open

        index_path = os.path.join(path, "model.safetensors.index.json")
        single_path = os.path.join(path, "model.safetensors")
        if os.path.exists(single_path):
            shards = [single_path]
        elif os.path.exists(index_path):
            import json

            with open(index_path, "r") as f:
                weight_map = json.load(f)["weight_map"]
            shards = sorted(
                {os.path.join(path, shard) for key, shard in weight_map.items() if key.startswith(cls.MERGED_PREFIX)}
            )
        else:
            raise FileNotFoundError(
                f"No vision_tower.safetensors, model.safetensors or model.safetensors.index.json in {path}"
            )

        state = {}
        for shard in shards:
            rank0_print(f"Reading merged vision tower weights from: {shard}")
            with safe_open(shard, framework="pt", device="cpu") as f:
                for key in f.keys():
                    if key.startswith(cls.MERGED_PREFIX):
                        state[key[len(cls.MERGED_PREFIX):]] = f.get_tensor(key)
        if not state:
            raise FileNotFoundError(f"No '{cls.MERGED_PREFIX}*' tensors found in {path}")
        return state

    def load_model(self, model_path=None, device_map=None, load_weights=True):
        if self.is_loaded:
            return

        if self.vision_tower is None:
            self._build_backbone()

        if load_weights:
            path_to_load = model_path if model_path is not None else self.vision_tower_name
            rank0_print(f"Loading openPangu-VL vision tower weights from path: {path_to_load}")
            state = self._read_visual_state_dict(path_to_load)
            incompatible = self.vision_tower.load_state_dict(state, strict=False)
            if incompatible.missing_keys:
                rank0_print(f"openPangu vision tower missing keys: {incompatible.missing_keys[:8]}")
            if incompatible.unexpected_keys:
                rank0_print(
                    f"openPangu vision tower unexpected keys: {incompatible.unexpected_keys[:8]}"
                )
        else:
            # A merged checkpoint already supplied the backbone weights through
            # the main state dict; reading them again from disk would overwrite
            # fine-tuned values with whatever `vision_tower_name` points at.
            rank0_print("openPangu-VL vision tower weights came from the main checkpoint.")

        # Guard against meta-initialized rope buffers on any load path.
        from llava.model.openpangu_remote import reinit_rope_buffers
        reinit_rope_buffers(self.vision_tower)

        self.is_loaded = True

    def _apply(self, fn, *args, **kwargs):
        # `.to(dtype=bfloat16)` also casts the non-persistent rope buffer
        # `inv_freq`, which rounds the rotary frequencies (e.g. 0.68129 ->
        # 0.67969) and perturbs every vision attention layer. Rebuild it in fp32
        # after any dtype/device move; the backbone itself stays in bf16.
        result = super()._apply(fn, *args, **kwargs)
        if self.vision_tower is not None:
            from llava.model.openpangu_remote import reinit_rope_buffers
            reinit_rope_buffers(self.vision_tower)
        return result

    def forward(self, hidden_states: torch.Tensor, grid_thw: torch.Tensor, **kwargs):
        """Run the whole openPangu visual stack on packed patches.

        Args:
            hidden_states: (num_patches, C * T * P * P) packed, normalized patches.
            grid_thw: (num_images, 3) grid of temporal/height/width patches.
        Returns:
            (merged_seq, out_hidden_size) visual features, window order restored.
        """
        # Model-side preprocessing, exactly as the original get_image_features:
        # cast to backbone dtype, view each (C*P*P) patch as (C, P, P), fused
        # rescale+normalize, flatten back. The PatchEmbed adapter then
        # duplicates each channel plane across the temporal axis.
        param_dtype = self.vision_tower.blocks[0].norm1.weight.dtype
        hidden_states = hidden_states.to(dtype=param_dtype)
        n, feat = hidden_states.shape
        p = self._config.patch_size
        c = self._config.in_channels
        hidden_states = hidden_states.reshape(n, c, p, p)
        hidden_states = rescale_and_normalize(
            hidden_states,
            do_rescale=True,
            rescale_factor=1.0 / 255.0,
            do_normalize=True,
            image_mean=list(OpenPanguVLPatchPacker.image_mean),
            image_std=list(OpenPanguVLPatchPacker.image_std),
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
    def config(self):
        if self.is_loaded:
            return self.vision_tower.config
        return self._config

    @property
    def hidden_size(self):
        # Output feature dim of the visual stack (projector input dim).
        return self._config.out_hidden_size
