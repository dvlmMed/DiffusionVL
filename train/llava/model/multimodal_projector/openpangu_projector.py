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

"""openPangu-VL projector for DiffusionVL.

The vision tower already performs the two-branch fusion (blocks -1/-3 ->
merger.0/merger.1 -> sum -> un-shuffle) and emits (seq, out_hidden_size).
This projector applies the remaining `visual.vision_projection` from the
original checkpoint: silu + Linear(3584 -> LM hidden, bias).
"""

import torch
from torch import nn

from llava.model.openpangu_remote import ProjectionSingle


class LlavaOpenPanguProjector(nn.Module):
    """Projector wrapping openPangu-VL's `visual.vision_projection`."""

    def __init__(self, vision_config, lm_hidden_size=None):
        super().__init__()
        if lm_hidden_size is None:
            # Fallback for construction paths that only hand over the vision
            # config; openPangu-VL-7B uses a 4096 LM hidden size.
            lm_hidden_size = 4096
        self.merger = ProjectionSingle(vision_config.out_hidden_size, lm_hidden_size)

    def forward(self, features):
        """Project the tower's fused features into LM embedding space.

        Args:
            features: (seq_len, out_hidden_size) tensor from
                `LlavaOpenPanguVisionTower.forward` (a 3-tuple from towers with
                extra outputs is tolerated by taking the first element).
        Returns:
            (seq_len, lm_hidden_size) visual embeddings.
        """
        if isinstance(features, tuple):
            features = features[0]
        return self.merger(features)
