# SPDX-License-Identifier: Apache-2.0
"""Multimodal processor for openPangu-VL (DiffusionVL).

The checkpoint's shipped `preprocessor_config.json` is a Qwen2-VL recipe and
must not be used: openPangu packs RAW 0-255 patches in merged-unit order with
`temporal_patch_size=1`, and applies rescale+normalize inside the vision tower.
`OpenPanguImagePreprocessor` below is a direct port of the reference
`OpenPanguVLImageProcessor.preprocess`.
"""
from typing import List, Optional, Tuple

import numpy as np
import torch
from PIL import Image

from sglang.srt.managers.req_types import (
    MultimodalDataItem,
    MultimodalProcessorOutput,
)
from sglang.srt.multimodal.modality import Modality
from sglang.srt.multimodal.processors.base_processor import BaseMultimodalProcessor

from sglang_adapter.openpangu_vl import DiffusionVLOpenPanguVLForConditionalGeneration


class OpenPanguImagePreprocessor:
    """RAW packed patches in merged-unit-grouped order (reference behaviour)."""

    patch_size = 14
    merge_size = 2
    image_mean = (0.48145466, 0.4578275, 0.40821073)
    image_std = (0.26862954, 0.26130258, 0.27577711)

    def __init__(self, min_pixels: int = 50176, max_pixels: int = 3312400):
        self.min_pixels = int(min_pixels)
        self.max_pixels = int(max_pixels)

    def preprocess(self, images) -> Tuple[torch.Tensor, torch.Tensor]:
        from transformers.models.qwen2_vl.image_processing_qwen2_vl import smart_resize

        single = isinstance(images, Image.Image)
        imgs = [images] if single else list(images)
        P, M = self.patch_size, self.merge_size

        outs, grids = [], []
        for im in imgs:
            im = im.convert("RGB")
            w, h = im.size
            nh, nw = smart_resize(
                h, w, factor=P * M, min_pixels=self.min_pixels, max_pixels=self.max_pixels
            )
            im = im.resize((nw, nh), Image.BILINEAR)
            x = torch.from_numpy(np.asarray(im).copy()).permute(2, 0, 1).float()
            gh, gw = nh // P, nw // P
            x = (
                x.view(3, gh // M, M, P, gw // M, M, P)
                .permute(1, 4, 2, 5, 0, 3, 6)
                .reshape(gh * gw, 3 * P * P)
            )
            outs.append(x)
            grids.append([1, gh, gw])

        return torch.cat(outs, dim=0), torch.tensor(grids, dtype=torch.long)


class OpenPanguVLImageProcessor(BaseMultimodalProcessor):
    models = [DiffusionVLOpenPanguVLForConditionalGeneration]

    def __init__(self, hf_config, server_args, _processor, *args, **kwargs):
        super().__init__(hf_config, server_args, _processor, *args, **kwargs)
        self.model_type = "openpangu_vl"
        self.image_token_id = hf_config.image_token_id
        self.vision_start_id = getattr(hf_config, "vision_start_token_id", None)
        self.vision_end_id = getattr(hf_config, "vision_end_token_id", None)
        self.image_processor = OpenPanguImagePreprocessor(
            min_pixels=getattr(hf_config, "min_pixels", 50176),
            max_pixels=getattr(hf_config, "max_pixels", 3312400),
        )
        # The cached-artifact fast path builds input_ids without calling this
        # class, so keep requests on the plain path.
        self.uses_media_artifacts_without_cache = False

    def _tokenize(self, input_text) -> List[int]:
        if isinstance(input_text, str):
            # Match the HF DiffusionVLOpenPanguVLProcessor: accept both the
            # native wrapper and the literal LLaVA "<image>" marker (used by
            # the chat template / MedEvalKit). The raw tokenizer does not map
            # "<image>" to the image token, so normalize it first.
            text = input_text.replace(
                "<image>", "[unused18][unused19][unused20]"
            )
            # `_processor` may be an AutoProcessor (with .tokenizer) or the
            # bare slow tokenizer itself, depending on how the checkpoint's
            # processor class resolves.
            tok = getattr(self._processor, "tokenizer", self._processor)
            return tok(text)["input_ids"]
        return list(input_text)

    def _expand_image_tokens(self, ids: List[int], grids: torch.Tensor):
        """Replace each image token with `t*h*w/merge^2` copies; return offsets."""
        counts = [
            int(t) * int(h) * int(w) // (2 * 2) for t, h, w in grids.tolist()
        ]
        out: List[int] = []
        offsets: List[Tuple[int, int]] = []
        img_idx = 0
        for token in ids:
            if token != self.image_token_id:
                out.append(token)
                continue
            if img_idx >= len(counts):
                raise ValueError("more image tokens in the prompt than images")
            n = counts[img_idx]
            # SGLang's offsets are inclusive (start, end) pairs.
            offsets.append((len(out), len(out) + n - 1))
            out.extend([self.image_token_id] * n)
            img_idx += 1
        if img_idx != len(counts):
            raise ValueError(f"{len(counts)} images but {img_idx} image tokens")
        return out, offsets

    async def process_mm_data_async(
        self,
        image_data,
        input_text,
        request_obj,
        *args,
        **kwargs,
    ) -> Optional[MultimodalProcessorOutput]:
        from sglang.srt.multimodal.media_io import load_image

        if not image_data:
            return MultimodalProcessorOutput(
                mm_items=[], input_ids=self._tokenize(input_text)
            )

        images = [load_image(item, False)[0] for item in image_data]
        pixel_values, grid_thw = self.image_processor.preprocess(images)
        ids = self._tokenize(input_text)
        ids, offsets = self._expand_image_tokens(ids, grid_thw)

        items = []
        patch_offset = 0
        for (start, end), grid in zip(offsets, grid_thw):
            n_patches = int(grid[0]) * int(grid[1]) * int(grid[2])
            items.append(
                MultimodalDataItem(
                    modality=Modality.IMAGE,
                    feature=pixel_values[patch_offset : patch_offset + n_patches],
                    offsets=[(start, end)],
                    model_specific_data={"image_grid_thw": grid.unsqueeze(0)},
                )
            )
            patch_offset += n_patches

        # openPangu's MRoPE is Qwen2-VL's algorithm (3-axis grid positions for
        # image tokens, sequential text positions elsewhere); "qwen2_vl" is the
        # matching branch in SGLang's rope-index helper. The lane-order
        # difference lives in OpenPanguMRotaryEmbedding, not here.
        from sglang.srt.layers.rotary_embedding.mrope import MRotaryEmbedding

        mrope_positions, mrope_position_delta = MRotaryEmbedding.get_rope_index(
            spatial_merge_size=2,
            image_token_id=self.image_token_id,
            video_token_id=-1,  # never matches; avoids `tensor == None`
            vision_start_token_id=self.vision_start_id,
            model_type="qwen2_vl",
            input_ids=torch.tensor(ids, dtype=torch.long).unsqueeze(0),
            image_grid_thw=grid_thw,
            video_grid_thw=None,
        )
        mrope_positions = mrope_positions.squeeze(1)
        print(
            f"[OP-PROC] n_ids={len(ids)} grid={grid_thw.tolist()} "
            f"mrope={None if mrope_positions is None else tuple(mrope_positions.shape)} "
            f"delta={None if mrope_position_delta is None else mrope_position_delta.reshape(-1).tolist()}",
            flush=True,
        )

        return MultimodalProcessorOutput(
            mm_items=items,
            input_ids=ids,
            padded_input_ids=ids,
            im_token_id=self.image_token_id,
            im_start_id=self.vision_start_id,
            im_end_id=self.vision_end_id,
            mrope_positions=mrope_positions,
            mrope_position_delta=mrope_position_delta,
        )
