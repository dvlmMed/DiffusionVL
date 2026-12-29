#!/usr/bin/env python
"""CPU unit tests for the canvas-prefill helpers (P1).

The helpers live in the patched SGLang tree at
``sglang.srt.dllm.prefill_canvas``; see PATCHES.md.  Run with:

    CUDA_VISIBLE_DEVICES="" /public/users/xuemaixuan/envs/sglang-venv/bin/python \
        sglang_adapter/test_prefill_canvas.py

Semantics under test
--------------------
A canvas prefill forward runs ``extend_len = N * block_size`` query tokens
with ``prefix_len`` already-encoded tokens in front.  Block diffusion allows
each query in block ``b`` to see every token of blocks ``< b`` and every
token of block ``b`` (bidirectional inside the block), and nothing from
blocks ``> b``.  The dense mask passed to the Triton extend kernel has one
row per extend query and ``prefix_len + extend_len`` columns; prefix columns
are always visible (the kernel skips them when ``skip_prefix_custom_mask``).
"""

import os
import sys
from types import SimpleNamespace

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import torch

from sglang.srt.dllm.prefill_canvas import (
    block_causal_mask,
    build_canvas_masks,
    canvas_extend_len,
)


def test_canvas_extend_len_alignment():
    # Whole blocks only; never crosses into the mask tail.
    assert canvas_extend_len(1003, 8, 2048) == 1000
    assert canvas_extend_len(1003, 4, 2048) == 1000
    assert canvas_extend_len(1000, 8, 2048) == 1000
    assert canvas_extend_len(2048, 8, 2048) == 2048
    assert canvas_extend_len(4096, 8, 2048) == 2048
    assert canvas_extend_len(12, 8, 128) == 8
    assert canvas_extend_len(7, 8, 2048) == 0  # less than one block
    assert canvas_extend_len(0, 8, 2048) == 0
    assert canvas_extend_len(1003, 8, 0) == 0  # canvas disabled


def test_canvas_extend_len_small_canvas():
    assert canvas_extend_len(1003, 8, 100) == 96  # min(1003,100)=100 -> 96
    assert canvas_extend_len(1003, 8, 7) == 0
    assert canvas_extend_len(1003, 8, 8) == 8


def test_mask_single_block_square():
    # One block, prefix 0: everyone sees everyone.
    m = block_causal_mask(0, 4, 4)
    assert m.shape == (4, 4)
    assert m.dtype == torch.int8
    assert bool(m.all())


def test_mask_two_blocks_causal_across_blocks():
    m = block_causal_mask(0, 8, 4)
    assert m.shape == (8, 8)
    # Block 0 rows see only block 0.
    for q in range(4):
        assert m[q].tolist() == [1, 1, 1, 1, 0, 0, 0, 0]
    # Block 1 rows see blocks 0 and 1.
    for q in range(4, 8):
        assert m[q].tolist() == [1] * 8


def test_mask_prefix_visible_and_row_stride():
    # Prefix 5, extend 4, block 4: row stride is prefix+extend.
    m = block_causal_mask(5, 4, 4)
    assert m.shape == (4, 9)
    # Every row sees all 5 prefix columns.
    assert bool(m[:, :5].all())
    # And its own block's extend columns (5..8).
    assert bool(m[:, 5:].all())
    # A partial second extend block: extend 5, block 4 -> q=4 sees 0..8.
    m = block_causal_mask(5, 5, 4)
    assert m.shape == (5, 10)
    assert m[3].tolist() == [1] * 9 + [0]
    assert m[4].tolist() == [1] * 10


def test_mask_matches_reference_block_tril():
    # Reference: build the (P+E)x(P+E) block-causal matrix for the whole
    # sequence and compare the extend-row slice against the helper.
    for block in (4, 8):
        for prefix, extend in ((0, 16), (3, 16), (5, 4), (0, 4), (7, 12)):
            if prefix % block != 0:
                # prefix is always block-aligned in the engine; skip others
                continue
            seq = prefix + extend
            q_idx = torch.arange(seq)
            kv_idx = torch.arange(seq)
            ref = ((kv_idx[None, :] // block) <= (q_idx[:, None] // block)) | (
                kv_idx[None, :] < prefix
            )
            got = block_causal_mask(prefix, extend, block)
            assert torch.equal(got.bool(), ref[prefix:]), (block, prefix, extend)


def test_mask_no_future_blocks():
    m = block_causal_mask(0, 16, 4)
    for q in range(16):
        for kv in range(16):
            if (kv // 4) > (q // 4):
                assert m[q, kv].item() == 0


def test_build_canvas_masks_batch_concat():
    # Two requests: (P=4,E=8) and (P=0,E=4), block 4.
    mask, indptr = build_canvas_masks([(4, 8, 4), (0, 4, 4)])
    assert indptr == [0, 8 * 12, 8 * 12 + 4 * 4]
    assert mask.shape == (8 * 12 + 4 * 4,)
    assert mask.dtype == torch.int8
    first = mask[: 8 * 12].view(8, 12)
    assert torch.equal(first.bool(), block_causal_mask(4, 8, 4).bool())
    second = mask[8 * 12 :].view(4, 4)
    assert torch.equal(second.bool(), block_causal_mask(0, 4, 4).bool())


def test_build_canvas_masks_empty():
    mask, indptr = build_canvas_masks([])
    assert mask.shape == (0,)
    assert indptr == [0]


def test_mask_values_binary():
    m = block_causal_mask(8, 32, 8)
    assert set(m.unique().tolist()) <= {0, 1}


def _load_low_confidence():
    import importlib

    return importlib.import_module("sglang.srt.dllm.algorithm.low_confidence")


class _FakeModelRunner:
    def __init__(self):
        self.calls = 0
        self.device = torch.device("cpu")

    def forward(self, forward_batch, pp_proxy_tensors=None):
        self.calls += 1
        return SimpleNamespace(logits_output=None, can_run_graph=False)


def _make_algorithm(block_size=8):
    mod = _load_low_confidence()
    config = SimpleNamespace(
        block_size=block_size,
        mask_id=15,
        first_done_first_out_mode=True,
        algorithm_config={"mode": "hybrid", "threshold": 0.9, "steps": 3},
    )
    return mod.LowConfidence(config)


def _make_canvas_batch(prefix_lens, extend_lens, block_size=8):
    return SimpleNamespace(
        forward_mode=SimpleNamespace(is_dllm_extend=lambda: True),
        batch_size=len(extend_lens),
        input_ids=torch.zeros(sum(extend_lens), dtype=torch.long),
        extend_prefix_lens_cpu=list(prefix_lens),
        extend_seq_lens_cpu=list(extend_lens),
        dllm_prefill_canvas=False,
        dllm_canvas_mask=None,
        dllm_canvas_mask_indptr=None,
    )


def test_algorithm_detects_canvas_batch():
    algo = _make_algorithm(block_size=8)
    canvas = _make_canvas_batch([8], [16], block_size=8)
    assert algo._is_canvas_batch(canvas)
    block = _make_canvas_batch([8], [8], block_size=8)
    assert not algo._is_canvas_batch(block)


def test_algorithm_canvas_run_single_request():
    algo = _make_algorithm(block_size=8)
    runner = _FakeModelRunner()
    batch = _make_canvas_batch([8], [16], block_size=8)
    out = algo.run(runner, batch)
    assert runner.calls == 1
    logits, next_ids, accept, states, can_graph = out
    assert logits is None and next_ids is None and accept is None
    assert states is None  # incoming algo_states passed through unchanged
    assert can_graph is False
    assert batch.dllm_prefill_canvas is True
    mask = batch.dllm_canvas_mask
    # The kernel consumes a flat concatenation; compare the reshaped view.
    assert mask.shape == (16 * 24,)
    assert torch.equal(
        mask.view(16, 24).bool(), block_causal_mask(8, 16, 8).bool()
    )
    assert batch.dllm_canvas_mask_indptr.tolist() == [0, 16 * 24]


def test_algorithm_canvas_run_two_requests():
    algo = _make_algorithm(block_size=4)
    runner = _FakeModelRunner()
    batch = _make_canvas_batch([0, 8], [16, 8], block_size=4)
    algo.run(runner, batch)
    assert runner.calls == 1
    assert batch.dllm_canvas_mask.shape == (16 * 16 + 8 * 16,)
    assert batch.dllm_canvas_mask_indptr.tolist() == [
        0,
        16 * 16,
        16 * 16 + 8 * 16,
    ]


def test_algorithm_canvas_preserves_states():
    algo = _make_algorithm(block_size=8)
    runner = _FakeModelRunner()
    batch = _make_canvas_batch([0], [32], block_size=8)
    sentinel = [None, object()][:1]
    _, _, _, states, _ = algo.run(runner, batch, algo_states=sentinel)
    assert states is sentinel


if __name__ == "__main__":
    tests = [(name, fn) for name, fn in sorted(globals().items()) if name.startswith("test_")]
    failed = []
    for name, fn in tests:
        try:
            fn()
            print(f"PASS {name}")
        except Exception as exc:  # noqa: BLE001
            failed.append((name, exc))
            print(f"FAIL {name}: {exc!r}")
    print(f"\n{len(tests) - len(failed)}/{len(tests)} tests passed")
    sys.exit(1 if failed else 0)
