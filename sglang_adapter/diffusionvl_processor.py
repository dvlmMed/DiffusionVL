# SPDX-License-Identifier: Apache-2.0
"""Multimodal processor registration for DiffusionVL-Qwen3VL.

DiffusionVL-Qwen3VL checkpoints use the LLaVA-style ``<image>`` splice the
training code and HF processor use:

* ``DiffusionVLQwen3VLProcessor`` turns the literal ``<image>`` marker into
  ``IMAGE_TOKEN_INDEX`` (-200);
* ``prepare_inputs_labels_for_multimodal`` replaces each -200 with the image's
  feature tokens (``grid_t * grid_h * grid_w / merge_size**2`` of them), with
  no ``<|vision_start|>`` / ``<|vision_end|>`` tokens around the span;
* ``build_qwen3vl_mrope_position_ids`` lays the 3D MRoPE positions over the
  expanded sequence, starting the image grid at the current text position and
  advancing the cursor by ``max(grid_h, grid_w)`` afterwards.

Stock SGLang Qwen3-VL processing keeps the two vision-boundary tokens and runs
``get_rope_index`` over them, which shifts every visual/text position and adds
two extra embeddings to the prompt. For accuracy-parity evaluation we instead
normalize every accepted marker (native vision triple or legacy ``<image>``) to
``<image>``, let the HF processor produce ``-200`` ids, and expand them with
the exact HF layout and MRoPE formula. The resulting ``mrope_positions`` /
``mrope_position_delta`` ride back on the processor output, which
``QwenVLImageProcessor._process_mm_data_uncached`` already honors via
``_get_precomputed_mrope_from_output``.

The image pixel limits default to the checkpoint's preprocessor config; set
``DIFFUSIONVL_MIN_PIXELS`` / ``DIFFUSIONVL_MAX_PIXELS`` to reproduce an eval
config that overrides them (e.g. MedEvalKit's 147456 / 1048576).
"""

import os
import re
from typing import List, Sequence, Tuple

import torch

from sglang.srt.multimodal.processors.base_processor import MultimodalSpecialTokens
from sglang.srt.multimodal.processors.qwen_vl import QwenVLImageProcessor

from sglang_adapter.diffusionvl_qwen3_vl import (
    DiffusionVLQwen3VLForConditionalGeneration,
)

IMAGE_TOKEN_INDEX = -200


def expand_hf_image_tokens(
    input_ids,
    grids,
    image_token_id: int,
    spatial_merge_size: int,
) -> Tuple[torch.Tensor, List[List[Tuple[int, int]]], List[int]]:
    """Expand DiffusionVL ``-200`` placeholders to HF's spliced layout.

    ``input_ids`` is the HF processor output with one -200 per image. Each -200
    is replaced by ``t * h * w // merge^2`` copies of ``image_token_id``, in
    place. Returns ``(expanded_ids, spans_per_row, counts)`` where each span is
    an inclusive ``(start, end)`` range in the expanded row.
    """
    grid_rows = grids.tolist() if hasattr(grids, "tolist") else grids
    merge_area = int(spatial_merge_size) ** 2
    counts = []
    for grid in grid_rows:
        t, h, w = int(grid[0]), int(grid[1]), int(grid[2])
        if (t * h * w) % merge_area:
            raise ValueError("image grid is not divisible by spatial_merge_size^2")
        counts.append(t * h * w // merge_area)

    rows = input_ids.tolist() if hasattr(input_ids, "tolist") else input_ids
    if rows and not isinstance(rows[0], list):
        rows = [rows]

    expanded_rows = []
    spans_per_row = []
    for row in rows:
        out: List[int] = []
        spans: List[Tuple[int, int]] = []
        image_idx = 0
        for token in row:
            if token != IMAGE_TOKEN_INDEX:
                out.append(token)
                continue
            if image_idx >= len(counts):
                raise ValueError(
                    f"prompt has more <image> placeholders than the "
                    f"{len(counts)} image(s) it was processed with"
                )
            start = len(out)
            out.extend([image_token_id] * counts[image_idx])
            spans.append((start, len(out) - 1))
            image_idx += 1
        if image_idx != len(counts):
            raise ValueError(
                f"{len(counts)} image(s) were processed but the prompt used "
                f"{image_idx} <image> placeholder(s); the images would be dropped"
            )
        expanded_rows.append(out)
        spans_per_row.append(spans)

    expanded = torch.tensor(expanded_rows, dtype=torch.long)
    return expanded, spans_per_row, counts


def build_diffusionvl_mrope_positions(
    input_len: int,
    spans: Sequence[Tuple[int, int]],
    grids,
    spatial_merge_size: int,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """HF ``build_qwen3vl_mrope_position_ids`` for one unpadded sample.

    ``spans`` are inclusive image-token ranges in the expanded sequence and
    ``grids`` the matching ``[t, h, w]`` image grids. Returns positions of
    shape ``(3, input_len)`` and ``mrope_position_delta`` of shape ``(1, 1)``.
    """
    grid_rows = grids.tolist() if hasattr(grids, "tolist") else list(grids)
    if len(spans) != len(grid_rows):
        raise ValueError(
            f"Qwen3-VL visual span/grid mismatch: {len(spans)} spans vs "
            f"{len(grid_rows)} grids"
        )
    merge = int(spatial_merge_size)
    segments: List[torch.Tensor] = []
    cursor = 0
    current_pos = 0
    for (start, end), grid in zip(spans, grid_rows):
        span_start = int(start)
        span_end = int(end) + 1
        if span_start < cursor or span_end < span_start:
            raise ValueError(f"invalid Qwen3-VL visual span {(start, end)}")
        text_length = span_start - cursor
        if text_length:
            text_pos = torch.arange(
                current_pos, current_pos + text_length, dtype=torch.long
            )
            segments.append(text_pos.unsqueeze(0).expand(3, -1))
            current_pos += text_length

        visual_length = span_end - span_start
        grid_t = int(grid[0])
        grid_h = int(grid[1]) // merge
        grid_w = int(grid[2]) // merge
        expected = grid_t * grid_h * grid_w
        if visual_length > expected:
            raise ValueError(
                f"Qwen3-VL visual span length {visual_length} exceeds "
                f"grid-derived length {expected}"
            )
        if visual_length:
            temporal = torch.arange(grid_t, dtype=torch.long)
            height = torch.arange(grid_h, dtype=torch.long) + current_pos
            width = torch.arange(grid_w, dtype=torch.long) + current_pos
            t_grid, h_grid, w_grid = torch.meshgrid(
                temporal, height, width, indexing="ij"
            )
            vision_pos = torch.stack([t_grid, h_grid, w_grid], dim=0).reshape(3, -1)
            vision_pos[0] += current_pos
            segments.append(vision_pos[:, :visual_length])
            current_pos += max(grid_h, grid_w)
        cursor = span_end

    trailing_length = int(input_len) - cursor
    if trailing_length:
        text_pos = torch.arange(
            current_pos, current_pos + trailing_length, dtype=torch.long
        )
        segments.append(text_pos.unsqueeze(0).expand(3, -1))

    if segments:
        positions = torch.cat(segments, dim=1)
    else:
        positions = torch.empty((3, 0), dtype=torch.long)
    if positions.shape[1] != int(input_len):
        raise ValueError(
            f"Qwen3-VL MRoPE length mismatch: built {positions.shape[1]}, "
            f"expected {input_len}"
        )
    delta = (positions.max() + 1 - int(input_len)).reshape(1, 1)
    return positions, delta


class DiffusionVLQwen3VLImageProcessor(QwenVLImageProcessor):
    models = [DiffusionVLQwen3VLForConditionalGeneration]

    def __init__(self, hf_config, server_args, _processor, *args, **kwargs):
        super().__init__(hf_config, server_args, _processor, *args, **kwargs)
        self.model_type = "qwen3_vl"
        self._image_token_id = hf_config.image_token_id
        # The cached-artifact fast path builds input_ids with per-item hash
        # placeholders and never calls process_mm_data, so the image-token
        # expansion below would be skipped. Force the uncached path.
        self.uses_media_artifacts_without_cache = False

        # DiffusionVL uses the legacy <image> splice, not the native vision
        # markers. Normalize both accepted spellings to <image> in load_mm_data
        # so the HF processor emits -200 placeholders.
        self.mm_tokens = MultimodalSpecialTokens(
            image_token="<image>",
            image_token_id=hf_config.image_token_id,
            image_token_regex=re.compile(
                r"<\|vision_start\|>(?:<\|image_pad\|>)+<\|vision_end\|>|<image>"
            ),
            video_token_id=getattr(hf_config, "video_token_id", None),
            audio_token_id=getattr(hf_config, "audio_token_id", None),
        ).build(_processor)

        for env_name, attr in (
            ("DIFFUSIONVL_MIN_PIXELS", "min_pixels"),
            ("DIFFUSIONVL_MAX_PIXELS", "max_pixels"),
        ):
            value = os.environ.get(env_name)
            if value:
                setattr(self._processor.image_processor, attr, int(value))

    def _token_counts(self, grids) -> List[int]:
        merge_area = self._spatial_merge_size**2
        out = []
        for grid in grids.tolist() if hasattr(grids, "tolist") else grids:
            t, h, w = int(grid[0]), int(grid[1]), int(grid[2])
            out.append(t * h * w // merge_area)
        return out

    def process_mm_data(self, input_text, images=None, videos=None, audios=None, **kwargs):
        # fast_load_mm_data hands the prompt over untouched, so a native
        # <|vision_start|><|image_pad|><|vision_end|> triple from the OpenAI
        # chat path (or server warmup) still needs collapsing to the literal
        # <image> marker the HF checkpoint processor expects.
        if images and isinstance(input_text, str):
            input_text = self.mm_tokens.image_token_regex.sub(
                self.mm_tokens.image_token, input_text
            )
        ret = super().process_mm_data(
            input_text, images=images, videos=videos, audios=audios, **kwargs
        )
        data = dict(ret)
        input_ids = data.get("input_ids")
        grids = data.get("image_grid_thw")
        if input_ids is not None and grids is not None:
            expanded, spans_per_row, _counts = expand_hf_image_tokens(
                input_ids,
                grids,
                self._image_token_id,
                self._spatial_merge_size,
            )
            if len(spans_per_row) != 1:
                raise ValueError(
                    f"DiffusionVL processor expects one prompt per call, got "
                    f"{len(spans_per_row)}"
                )
            spans = spans_per_row[0]
            data["input_ids"] = expanded
            # Inclusive ranges so collect_mm_items_from_processor_output binds
            # the spliced feature span(s) in the expanded token sequence.
            data["offsets"] = [[start, end] for start, end in spans]
            positions, delta = build_diffusionvl_mrope_positions(
                expanded.shape[1], spans, grids, self._spatial_merge_size
            )
            data["mrope_positions"] = positions
            data["mrope_position_delta"] = delta
        return data
