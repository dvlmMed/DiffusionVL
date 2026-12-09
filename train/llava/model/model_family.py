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
"""Canonical DiffusionVL ``model_type`` names and family lookup.

Family dispatch used to key off substrings of the checkpoint *path*, e.g.
``"qwen3" in mm_vision_tower.lower()``. That picks the wrong branch as soon as a
checkpoint lands in a directory whose name does not mention the model, which is
the normal case for Trainer output directories such as
``.../medical_mix_image_sft_5ep/checkpoint-1060``. ``model_type`` is the one
identifier that always travels with the weights: the converters write it into
``config.json`` and ``PretrainedConfig.to_dict`` re-derives it from the config
class on every save. The training scripts pass the same string through
``--force_model_type``, so training and inference agree by construction.
"""

DIFFUSIONVL_QWEN3_5 = "diffusionvl_qwen3_5"
DIFFUSIONVL_QWEN3VL = "diffusionvl_qwen3vl"
DIFFUSIONVL_QWENVL = "diffusionvl_qwenvl"
DIFFUSIONVL_QWEN = "diffusionvl_qwen"
DIFFUSIONVL_OPENPANGUVL = "diffusionvl_openpanguvl"
LLAVA_QWEN = "llava_qwen"
LLAVA_LLADA = "llava_llada"
LLAVA_LLADA_BD3LM = "llava_llada_bd3lm"

KNOWN_FAMILIES = frozenset({
    DIFFUSIONVL_OPENPANGUVL,
    DIFFUSIONVL_QWEN3_5,
    DIFFUSIONVL_QWEN3VL,
    DIFFUSIONVL_QWENVL,
    DIFFUSIONVL_QWEN,
    LLAVA_QWEN,
    LLAVA_LLADA,
    LLAVA_LLADA_BD3LM,
})

# Qwen-based families: these share the Qwen loader branch and a right-padding
# tokenizer.
QWEN_FAMILIES = frozenset({
    DIFFUSIONVL_QWEN3_5,
    DIFFUSIONVL_QWEN3VL,
    DIFFUSIONVL_QWENVL,
    DIFFUSIONVL_QWEN,
    LLAVA_QWEN,
})

# Upstream (pre-conversion) model_types mapped to the DiffusionVL family that
# knows how to run those weights, so the vision-tower builder also works when
# pointed straight at an unconverted checkpoint.
_UPSTREAM_ALIASES = {
    "qwen3_5": DIFFUSIONVL_QWEN3_5,
    "qwen3_vl": DIFFUSIONVL_QWEN3VL,
    "qwen2_5_vl": DIFFUSIONVL_QWENVL,
    "qwen2_vl": DIFFUSIONVL_QWENVL,
    "llada_qwen": DIFFUSIONVL_QWENVL,
    "openpangu_vl": DIFFUSIONVL_OPENPANGUVL,
}

# Fields a composed config must not inherit from its text_config. Both name the
# *outer* model, so letting the inner value win makes the live config disagree
# with what to_dict() serializes: config.model_type would read "qwen3_vl_text"
# while config.json says "diffusionvl_qwen3vl".
COMPOSED_CONFIG_RESERVED_FIELDS = frozenset({"model_type", "architectures"})


def resolve_family(model_type):
    """Canonical DiffusionVL family for a model_type, or "" when unrecognized."""
    name = str(model_type or "").lower()
    if name in KNOWN_FAMILIES:
        return name
    return _UPSTREAM_ALIASES.get(name, "")


def inheritable_text_config_items(text_config):
    """text_config fields a composed config may copy onto itself."""
    return (
        (key, value)
        for key, value in text_config.to_dict().items()
        if key not in COMPOSED_CONFIG_RESERVED_FIELDS
    )
