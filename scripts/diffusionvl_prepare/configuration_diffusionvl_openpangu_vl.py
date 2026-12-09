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
"""DiffusionVL-openPanguVL configuration.

Self-contained counterpart of the training-side
`llava/model/language_model/llava_diffusionvl_openpanguvl.py::DiffusionVLOpenPanguVLConfig`
(no dependency on the `llava` package). The openPangu-VL text/vision configs are
the vendored `configuration_openpangu_vl.py`, which `add_self_contained_to_ckpt.py`
copies next to this file.
"""

from transformers.configuration_utils import PretrainedConfig

# The vendored openPangu config module is copied flat next to this file in the
# checkpoint, so a plain sibling relative import is all that is needed.
from .configuration_openpangu_vl import OpenPanguVLTextConfig, OpenPanguVLVisionConfig

# openPangu-VL token ids (see the vocabulary: [unusedN] reserved tokens).
OPENPANGU_IMAGE_TOKEN_ID = 46005  # [unused19]
OPENPANGU_VIDEO_TOKEN_ID = 144208  # [unused32]
OPENPANGU_VISION_START_TOKEN_ID = 45986  # [unused18]
OPENPANGU_VISION_END_TOKEN_ID = 46007  # [unused20]
OPENPANGU_MASK_TOKEN_ID = 46014  # [unused21], the BD3-LM mask embedding row
OPENPANGU_EOS_TOKEN_ID = 45892  # [unused10]
OPENPANGU_BOS_TOKEN_ID = 1  # <s>
OPENPANGU_PAD_TOKEN_ID = 2  # </s>

# Fields of the text config that must not overwrite the outer config: they
# identify the *outer* model (otherwise config.model_type would read
# "openpangu_vl_text" while config.json says "diffusionvl_openpanguvl").
_COMPOSED_CONFIG_RESERVED_FIELDS = frozenset({"model_type", "architectures"})


class DiffusionVLOpenPanguVLConfig(PretrainedConfig):
    """Configuration for DiffusionVL-openPanguVL (openPangu-VL + BD3-LM).

    Mirrors the training-side config. The text-model fields are flattened onto
    this object so the modeling code can read `config.hidden_size`,
    `config.rope_scaling`, ... directly.
    """

    model_type = "diffusionvl_openpanguvl"
    is_composition = True
    keys_to_ignore_at_inference = ["past_key_values"]
    # mrope_section / mrope_interleaved are openPangu specifics inside a
    # "default" rope dict that the generic validator does not know about.
    ignore_keys_at_rope_validation = {"mrope_section", "mrope_interleaved"}

    def __init__(
        self,
        vision_config=None,
        text_config=None,
        image_token_id=OPENPANGU_IMAGE_TOKEN_ID,
        video_token_id=OPENPANGU_VIDEO_TOKEN_ID,
        enable_bd3lm=True,
        bd3lm_block_size=8,
        mask_token_id=OPENPANGU_MASK_TOKEN_ID,
        tie_word_embeddings=False,
        **kwargs,
    ):
        super().__init__(tie_word_embeddings=tie_word_embeddings, **kwargs)

        if vision_config is None:
            vision_config = {}
        if text_config is None:
            text_config = {}
        if isinstance(vision_config, dict):
            vision_config = OpenPanguVLVisionConfig(**vision_config)
        if isinstance(text_config, dict):
            text_config = OpenPanguVLTextConfig(**text_config)
        self.vision_config = vision_config
        self.text_config = text_config

        self.enable_bd3lm = enable_bd3lm
        self.bd3lm_block_size = bd3lm_block_size
        self.mask_token_id = mask_token_id

        # Flatten the text config onto self.
        for key, value in self.text_config.to_dict().items():
            if key not in _COMPOSED_CONFIG_RESERVED_FIELDS:
                setattr(self, key, value)

        # The openPangu text config carries image_token_id / video_token_id =
        # None, so the flattening above would null the outer values. Re-apply
        # them afterwards; checkpoints saved by earlier runs hold null, which
        # falls back to the openPangu defaults.
        self.image_token_id = image_token_id if image_token_id is not None else OPENPANGU_IMAGE_TOKEN_ID
        self.video_token_id = video_token_id if video_token_id is not None else OPENPANGU_VIDEO_TOKEN_ID
        if getattr(self, "vision_start_token_id", None) is None:
            self.vision_start_token_id = OPENPANGU_VISION_START_TOKEN_ID
        if getattr(self, "vision_end_token_id", None) is None:
            self.vision_end_token_id = OPENPANGU_VISION_END_TOKEN_ID

        # openPangu's shipped config.json omits these; the tokenizer defines
        # them (bos <s>=1, eos [unused10]=45892, pad </s>=2). The text model
        # reads config.pad_token_id for the embedding padding_idx.
        if getattr(self, "pad_token_id", None) is None:
            self.pad_token_id = OPENPANGU_PAD_TOKEN_ID
        if getattr(self, "bos_token_id", None) is None:
            self.bos_token_id = OPENPANGU_BOS_TOKEN_ID
        if getattr(self, "eos_token_id", None) is None:
            self.eos_token_id = OPENPANGU_EOS_TOKEN_ID

    def to_dict(self):
        output = super().to_dict()
        output["vision_config"] = self.vision_config.to_dict() if hasattr(self.vision_config, "to_dict") else self.vision_config
        output["text_config"] = self.text_config.to_dict() if hasattr(self.text_config, "to_dict") else self.text_config
        return output


__all__ = ["DiffusionVLOpenPanguVLConfig"]
