# coding=utf-8
# Copyright 2025 The HustVL Team and The HuggingFace Inc. team. All rights reserved.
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
"""Checkpoint layout probing shared by the DiffusionVL model families.

Two checkpoint layouts exist in the wild:

*merged*
    Every tensor lives in ``model.safetensors`` (or its shards) under the
    runtime module names, i.e. ``model.vision_tower.vision_tower.*`` and
    ``model.mm_projector.merger.*``. Both the converter and the HF Trainer
    produce this layout, so it is the canonical one.

*split* (legacy)
    ``model.safetensors`` holds only the language backbone and the visual
    weights sit in ``vision_tower.safetensors`` / ``projector.safetensors`` /
    ``deepstack_merger.safetensors``, keyed without the module prefix.

The two need different treatment at load time, and guessing wrong is silent:
a merged checkpoint whose visual modules are built too late has its visual
weights dropped by ``from_pretrained`` and then re-read from an unrelated
directory. These helpers make the decision explicit and cheap by probing the
weight files' headers instead of their payloads.
"""

import json
import os

VISION_MODULE_PREFIX = "model.vision_tower."
PROJECTOR_MODULE_PREFIX = "model.mm_projector."

_INDEX_NAMES = ("model.safetensors.index.json", "pytorch_model.bin.index.json")
_SINGLE_NAMES = ("model.safetensors", "pytorch_model.bin")


def main_checkpoint_keys(model_path):
    """Tensor names in a checkpoint's main weight files, without reading payloads."""
    if not os.path.isdir(model_path):
        return set()

    for index_name in _INDEX_NAMES:
        index_path = os.path.join(model_path, index_name)
        if os.path.isfile(index_path):
            try:
                with open(index_path, "r") as fp:
                    return set(json.load(fp).get("weight_map", {}))
            except (OSError, ValueError):
                return set()

    single_path = os.path.join(model_path, "model.safetensors")
    if os.path.isfile(single_path):
        try:
            from safetensors import safe_open

            with safe_open(single_path, framework="pt") as fp:
                return set(fp.keys())
        except Exception:
            return set()

    return set()


def has_merged_visual_weights(model_path):
    """True when the main weight files already carry the visual submodules."""
    keys = main_checkpoint_keys(model_path)
    return any(key.startswith(VISION_MODULE_PREFIX) for key in keys)


def normalize_visual_config(config, model_path, default_projector_type):
    """Make ``config`` describe a merged checkpoint, returning whether it is one.

    For a merged checkpoint the visual submodules have to exist before
    ``from_pretrained`` applies the state dict, which only happens when
    ``LlavaMetaModel.__init__`` sees ``mm_vision_tower``. We also rebind that
    field to the checkpoint being loaded: checkpoints saved by the Trainer carry
    the absolute path of whatever they were fine-tuned *from*, and following it
    would load the wrong vision tower.
    """
    if not has_merged_visual_weights(model_path):
        return False

    config.mm_vision_tower = model_path
    config.vision_tower_pretrained = getattr(config, "vision_tower_pretrained", "")
    if not getattr(config, "mm_projector_type", None):
        config.mm_projector_type = default_projector_type
    config.eager_vision_backbone = True
    return True
