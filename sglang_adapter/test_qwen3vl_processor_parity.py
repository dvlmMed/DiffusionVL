#!/usr/bin/env python
"""CPU unit tests for DiffusionVL-Qwen3VL HF-parity multimodal processing.

Checks that the adapter's placeholder expansion and 3D MRoPE positions match
the HF checkpoint's ``prepare_inputs_labels_for_multimodal`` layout
(LLaVA-style ``<image>`` splice, no vision boundary tokens).

Run with:

    CUDA_VISIBLE_DEVICES="" /public/users/xuemaixuan/envs/sglang-venv/bin/python \
        sglang_adapter/test_qwen3vl_processor_parity.py
"""

import importlib.util
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import torch
from PIL import Image
from transformers import AutoProcessor

from sglang_adapter.diffusionvl_processor import (
    build_diffusionvl_mrope_positions,
    expand_hf_image_tokens,
)

CKPT_VIEW = Path(
    "/public/users/xuemaixuan/data/dvlm/outputs/diffusionvl_openpanguvl_combined224k/"
    "prep/qwen3vl_latest/ckpt_view"
)
IMAGE_TOKEN_ID = 151655


def _load_hf_builder():
    view_dir = str(CKPT_VIEW)
    if view_dir not in sys.path:
        sys.path.insert(0, view_dir)
    spec = importlib.util.spec_from_file_location(
        "hf_modeling_diffusionvl_qwen3_vl",
        CKPT_VIEW / "modeling_diffusionvl_qwen3_vl.py",
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.build_qwen3vl_mrope_position_ids


def _hf_layout(text, image):
    processor = AutoProcessor.from_pretrained(
        str(CKPT_VIEW), trust_remote_code=True, fix_mistral_regex=True
    )
    processor.image_processor.min_pixels = 147456
    processor.image_processor.max_pixels = 1048576
    inputs = processor(text=[text], images=[image], return_tensors="pt")
    return inputs["input_ids"], inputs["image_grid_thw"]


def test_expansion_and_positions_match_hf_single_image():
    image = Image.new("RGB", (512, 384), (120, 180, 90))
    text = (
        "<|im_start|>user\n<image>\nWhat organ is shown?<|im_end|>\n"
        "<|im_start|>assistant\n"
    )
    hf_ids, grids = _hf_layout(text, image)
    assert hf_ids.shape[0] == 1
    assert int((hf_ids == -200).sum()) == 1

    expanded, spans_per_row, counts = expand_hf_image_tokens(
        hf_ids, grids, IMAGE_TOKEN_ID, 2
    )
    spans = spans_per_row[0]
    n_img = counts[0]
    assert n_img == int(grids[0].prod()) // 4
    assert len(spans) == 1

    # Token stream is exactly HF text ids with -200 replaced in place.
    raw = hf_ids[0].tolist()
    pos = raw.index(-200)
    before, after = raw[:pos], raw[pos + 1 :]
    expected = before + [IMAGE_TOKEN_ID] * n_img + after
    assert expanded[0].tolist() == expected
    assert spans == [(len(before), len(before) + n_img - 1)]

    # HF model builds the same expanded sequence and MRoPE positions.
    hf_positions = _load_hf_builder()(
        attention_mask=torch.ones((1, len(expected)), dtype=torch.long),
        visual_spans=[[(len(before), len(before) + n_img)]],
        visual_grids=[[grids[0].tolist()]],
        spatial_merge_size=2,
    )
    positions, delta = build_diffusionvl_mrope_positions(
        len(expected), spans, grids, 2
    )
    assert torch.equal(positions, hf_positions[:, 0, :])
    assert int(delta.item()) == int(hf_positions.max()) + 1 - len(expected)
    # No vision boundary token and image span starts at text position 3.
    assert len(before) == 3
    assert positions[:, len(before) - 1].tolist() == [2, 2, 2]
    assert int(positions[0, len(before)].item()) == 3
    assert int(positions[1, len(before)].item()) == 3
    assert int(positions[2, len(before)].item()) == 3


def test_multiple_images_and_adjacent_spans():
    image = Image.new("RGB", (512, 384), (10, 20, 30))
    # Two adjacent <image> markers (same as MedEvalKit's multi-image prefix).
    text = (
        "<|im_start|>user\n<image><image>\nCompare these.<|im_end|>\n"
        "<|im_start|>assistant\n"
    )
    hf_ids, grids = _hf_layout(text, [image, image])
    assert int((hf_ids == -200).sum()) == 2
    expanded, spans_per_row, counts = expand_hf_image_tokens(
        hf_ids, grids, IMAGE_TOKEN_ID, 2
    )
    spans = spans_per_row[0]
    assert len(spans) == 2
    assert spans[0][1] + 1 == spans[1][0]  # adjacent expanded spans
    assert [e - s + 1 for s, e in spans] == counts

    hf_positions = _load_hf_builder()(
        attention_mask=torch.ones((1, expanded.shape[1]), dtype=torch.long),
        visual_spans=[[(s, e + 1) for s, e in spans]],
        visual_grids=[grids.tolist()],
        spatial_merge_size=2,
    )
    positions, delta = build_diffusionvl_mrope_positions(
        expanded.shape[1], spans, grids, 2
    )
    assert torch.equal(positions, hf_positions[:, 0, :])
    assert int(delta.item()) == int(hf_positions.max()) + 1 - expanded.shape[1]


def test_text_only_layout_unchanged():
    # A text prompt without image keeps standard sequential positions.
    ids = torch.tensor([[1, 2, 3, 4]], dtype=torch.long)
    expanded, spans_per_row, counts = expand_hf_image_tokens(ids, [], 151655, 2)
    assert expanded.tolist() == [[1, 2, 3, 4]]
    assert spans_per_row == [[]]
    assert counts == []


if __name__ == "__main__":
    test_expansion_and_positions_match_hf_single_image()
    test_multiple_images_and_adjacent_spans()
    test_text_only_layout_unchanged()
    print("ALL PASS")
