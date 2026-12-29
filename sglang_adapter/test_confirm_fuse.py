#!/usr/bin/env python
"""CPU unit tests for the confirm-fuse optimization (P2).

A confirm-fused decode round runs one ``2*block_size`` block-causal extend
``[confirm block | next mask block]``: the confirm block's final KV is
persisted and the next block's first denoise step is committed in the same
forward.  These tests drive ``LowConfidence._run_confirm_fused`` with fake
logits on CPU and check the returned token lists, accept lengths, carried
quota state and attached block-causal mask, plus the Req-level
``dllm_confirm_pending`` predicate.

Run with:

    CUDA_VISIBLE_DEVICES="" /public/users/xuemaixuan/envs/sglang-venv/bin/python \
        sglang_adapter/test_confirm_fuse.py
"""

import importlib
import os
import sys
from types import SimpleNamespace

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import torch

from sglang.srt.dllm.prefill_canvas import block_causal_mask

MASK = 15
VOCAB = 32


def _load_low_confidence():
    return importlib.import_module("sglang.srt.dllm.algorithm.low_confidence")


def _make_algorithm(block_size=4, mode="quota", threshold=0.9, steps=2):
    mod = _load_low_confidence()
    config = SimpleNamespace(
        block_size=block_size,
        mask_id=MASK,
        first_done_first_out_mode=True,
        algorithm_config={
            "mode": mode,
            "threshold": threshold,
            "steps": steps,
        },
    )
    return mod.LowConfidence(config)


class _LogitsRunner:
    """Fake model runner returning preset full logits and recording the batch."""

    def __init__(self, full_logits):
        self.full_logits = full_logits
        self.device = torch.device("cpu")
        self.calls = 0
        self.seen_batches = []

    def forward(self, forward_batch, pp_proxy_tensors=None):
        self.calls += 1
        self.seen_batches.append(forward_batch)
        return SimpleNamespace(
            logits_output=SimpleNamespace(full_logits=self.full_logits),
            can_run_graph=False,
        )


def _make_fused_batch(rows, prefix_lens, extend_lens, fuse_flags, prompt_mask=None):
    """rows: list of lists of token ids concatenated into input_ids."""
    flat = [tok for row in rows for tok in row]
    return SimpleNamespace(
        forward_mode=SimpleNamespace(is_dllm_extend=lambda: True),
        batch_size=len(extend_lens),
        input_ids=torch.tensor(flat, dtype=torch.long),
        extend_prefix_lens_cpu=list(prefix_lens),
        extend_seq_lens_cpu=list(extend_lens),
        dllm_prefill_canvas=False,
        dllm_canvas_mask=None,
        dllm_canvas_mask_indptr=None,
        dllm_confirm_fuse_flags=list(fuse_flags),
        dllm_prompt_mask=prompt_mask,
    )


def _logits_for_tokens(rows, token_logits):
    """Logits table where each row's masked slots favour ``token_logits``.

    ``token_logits`` maps (row_index, column_index) -> preferred token id
    (applied to every row of the batch at that column shape); all other
    logits are zero.
    """
    total = sum(len(r) for r in rows)
    logits = torch.zeros(total, VOCAB)
    off = 0
    for ri, row in enumerate(rows):
        for ci, _tok in enumerate(row):
            pref = token_logits.get((ri, ci))
            if pref is not None:
                logits[off + ci, pref] = 10.0
        off += len(row)
    return logits


def test_confirm_fused_single_request():
    algo = _make_algorithm(block_size=4, mode="quota", steps=2)
    rows = [[10, 11, 12, 13], [MASK, MASK, MASK, MASK]]
    # Position order inside the next block: pick 20 (highest), 21, 22, 23.
    pref = {(1, 4): 20, (1, 5): 21, (1, 6): 22, (1, 7): 23}
    logits = _logits_for_tokens(rows, pref)
    # Make confidences strictly ordered: 20 > 21 > 22 > 23.
    logits[4 + 0, 20] = 10.0
    logits[4 + 1, 21] = 9.0
    logits[4 + 2, 22] = 8.0
    logits[4 + 3, 23] = 7.0
    runner = _LogitsRunner(logits)
    batch = _make_fused_batch(rows, [276], [8], [True])

    logits_out, next_ids, accept, states, can_graph = algo.run(runner, batch)

    assert runner.calls == 1
    assert accept == [4]
    assert can_graph is False
    # confirm block emitted + next block's quota step-0 (top-2) committed
    assert next_ids == [[10, 11, 12, 13, 20, 21, MASK, MASK]]
    assert batch.input_ids.tolist() == [10, 11, 12, 13, 20, 21, MASK, MASK]
    assert states[0] is not None and states[0].m0 == 4 and states[0].t == 1
    # Block-causal mask over the two-block extend, lm_head NOT skipped.
    assert batch.dllm_prefill_canvas is False
    assert batch.dllm_canvas_mask.shape == (8 * (276 + 8),)
    assert torch.equal(
        batch.dllm_canvas_mask.view(8, 276 + 8).bool(),
        block_causal_mask(276, 8, 4).bool(),
    )
    assert batch.dllm_canvas_mask_indptr.tolist() == [0, 8 * (276 + 8)]


def test_confirm_fused_state_continues_to_completion():
    algo = _make_algorithm(block_size=4, mode="quota", steps=2)
    # Finish the block started by test_confirm_fused_single_request.
    state = _load_low_confidence()._QuotaState(4)
    state.t = 1
    ids = torch.tensor([[20, 21, MASK, MASK]], dtype=torch.long)
    logits = torch.zeros(1, 4, VOCAB)
    logits[0, 2, 22] = 10.0
    logits[0, 3, 23] = 9.0
    mask = ids == MASK
    done = algo._step_blocks(ids, logits, mask, [state])
    assert done == [False]  # masks existed before commit
    assert ids.tolist() == [[20, 21, 22, 23]]
    assert state.t == 2
    # Next round: no masks left -> confirm semantics (done=True pre-commit).
    confirm_logits = torch.zeros(1, 4, VOCAB)
    empty = torch.zeros(1, 4, dtype=torch.bool)
    done = algo._step_blocks(ids.clone(), confirm_logits, empty, [state])
    assert done == [True]


def test_confirm_fused_threshold_mode_and_partial_commit():
    algo = _make_algorithm(
        block_size=4, mode="hybrid", threshold=0.9, steps=2
    )
    rows = [[1, 2, 3, 4], [MASK, 5, MASK, 6]]
    # Slot 2 has a very peaked logit -> threshold fires for it (+ quota floor
    # of 1 for the single remaining mask, which is slot 2 itself). No other
    # masks remain => the next block is fully committed in this fused step.
    logits = torch.zeros(8, VOCAB)
    logits[4 + 2, 30] = 20.0  # slot 2 (mask)
    runner = _LogitsRunner(logits)
    batch = _make_fused_batch(rows, [12], [8], [True])
    _, next_ids, accept, states, _ = algo.run(runner, batch)
    assert accept == [4]
    assert next_ids == [[1, 2, 3, 4, MASK, 5, 30, 6]]
    # Hybrid mode carries a quota state whose t advanced by one step.
    assert states[0] is not None and states[0].m0 == 2 and states[0].t == 1


def test_confirm_fused_mixed_batch_offsets():
    algo = _make_algorithm(block_size=4, mode="quota", steps=2)
    fused_row = [10, 11, 12, 13, MASK, MASK, MASK, MASK]
    normal_row = [MASK, 7, 8, 9]
    rows = [fused_row, normal_row]
    logits = torch.zeros(12, VOCAB)
    # Fused next block: commit top-2 = 20, 21
    logits[4 + 0, 20] = 10.0
    logits[4 + 1, 21] = 9.0
    logits[4 + 2, 22] = 5.0
    logits[4 + 3, 23] = 4.0
    # Normal row has a single mask at column 0: commits 25.
    logits[8 + 0, 25] = 10.0
    runner = _LogitsRunner(logits)
    batch = _make_fused_batch(rows, [8, 12], [8, 4], [True, False])
    _, next_ids, accept, states, _ = algo.run(runner, batch)
    assert accept == [4, 0]
    assert next_ids[0] == [10, 11, 12, 13, 20, 21, MASK, MASK]
    assert next_ids[1] == [25, 7, 8, 9]
    assert batch.input_ids.tolist() == [
        10, 11, 12, 13, 20, 21, MASK, MASK, 25, 7, 8, 9
    ]
    assert states[0] is not None and states[1] is not None
    # Mask covers both requests with per-request (prefix, extend, block).
    expected = torch.cat(
        [
            block_causal_mask(8, 8, 4).reshape(-1),
            block_causal_mask(12, 4, 4).reshape(-1),
        ]
    )
    assert torch.equal(batch.dllm_canvas_mask.bool(), expected.bool())
    indptr = batch.dllm_canvas_mask_indptr.tolist()
    assert indptr == [0, 8 * 16, 8 * 16 + 4 * 16]


def test_confirm_fused_prompt_mask_protects_literal_mask():
    algo = _make_algorithm(block_size=4, mode="quota", steps=2)
    # The confirm block's first token is a literal mask id at a prompt
    # position (pos 276 < committed_len 277): it must NOT be treated as a
    # pending mask; the next block's slots are real masks.
    rows = [[MASK, 11, 12, 13], [MASK, MASK, MASK, MASK]]
    logits = torch.zeros(8, VOCAB)
    logits[4 + 0, 20] = 10.0
    logits[4 + 1, 21] = 9.0
    runner = _LogitsRunner(logits)
    batch = _make_fused_batch(rows, [276], [8], [True])
    batch.dllm_prompt_mask = torch.zeros(8, dtype=torch.bool)
    batch.dllm_prompt_mask[0] = True  # position 276 is a prompt token
    _, next_ids, accept, states, _ = algo.run(runner, batch)
    assert accept == [4]
    assert next_ids == [[MASK, 11, 12, 13, 20, 21, MASK, MASK]]


def test_req_confirm_pending_predicate():
    from sglang.srt.dllm.mixin.req import ReqDllmMixin

    class _Req(ReqDllmMixin):
        pass

    def make_req(**over):
        r = _Req()
        r.dllm_config = SimpleNamespace(
            block_size=4,
            mask_id=MASK,
            requires_separate_context_encoding=False,
        )
        r.dllm_incomplete_ids = [10, 11, 12, 13] if False else __import__(
            "array"
        ).array("q", [10, 11, 12, 13])
        r.kv = SimpleNamespace(holds_kv=True)
        r.prefix_len = 276
        r.dllm_block_offset = 276
        r.origin_input_ids = [0] * 277
        r.output_ids = []
        r.full_untruncated_fill_ids = __import__("array").array(
            "q", [0] * 276 + [10, 11, 12, 13]
        )
        for k, v in over.items():
            setattr(r, k, v)
        return r

    assert make_req().dllm_confirm_pending() is True
    # A remaining denoise mask blocks fusion.
    arr = __import__("array")
    fill = arr.array("q", [0] * 276 + [10, 11, 12, MASK])
    assert (
        make_req(full_untruncated_fill_ids=fill).dllm_confirm_pending() is False
    )
    # Literal mask id at a prompt position is not a pending mask.
    fill2 = arr.array("q", [0] * 276 + [MASK, 11, 12, 13])
    assert (
        make_req(
            dllm_incomplete_ids=arr.array("q", [MASK, 11, 12, 13]),
            full_untruncated_fill_ids=fill2,
        ).dllm_confirm_pending()
        is True
    )
    assert make_req(prefix_len=280).dllm_confirm_pending() is False
    assert (
        make_req(dllm_incomplete_ids=arr.array("q")).dllm_confirm_pending()
        is False
    )
    assert (
        make_req(kv=SimpleNamespace(holds_kv=False)).dllm_confirm_pending()
        is False
    )
    cfg = SimpleNamespace(
        block_size=4,
        mask_id=MASK,
        requires_separate_context_encoding=True,
    )
    assert make_req(dllm_config=cfg).dllm_confirm_pending() is False


def test_confirm_fused_batched_multiple_requests():
    """Batch>1 path must match per-request semantics for fused+normal rows."""
    algo = _make_algorithm(block_size=4, mode="quota", steps=2)
    rows = [
        [10, 11, 12, 13, MASK, MASK, MASK, MASK],  # fused: next block all masks
        [20, 21, 22, 23, MASK, MASK, MASK, MASK],  # fused
        [MASK, 7, 8, 9],                           # normal: one mask
        [5, 6, MASK, MASK],                         # normal: two masks
    ]
    logits = torch.zeros(24, VOCAB)
    # fused 0 next block rows 4..7: top-2 quota => 30,31
    logits[4 + 0, 30] = 10.0
    logits[4 + 1, 31] = 9.0
    logits[4 + 2, 32 - 2] = 3.0
    logits[4 + 3, 33 - 2] = 2.0
    # fused 1 next block rows 12..15: top-2 quota => 25,26
    logits[12 + 2, 25] = 11.0
    logits[12 + 3, 26] = 8.0
    # normal 2 row 16: single mask -> 24
    logits[16 + 0, 24] = 12.0
    # normal 3 rows 20..23: two masks -> 27,28
    logits[20 + 2, 27] = 10.0
    logits[20 + 3, 28] = 9.0
    runner = _LogitsRunner(logits)
    batch = _make_fused_batch(
        rows, [8, 8, 12, 12], [8, 8, 4, 4], [True, True, False, False]
    )
    _, next_ids, accept, states, _ = algo.run(runner, batch)
    assert accept == [4, 4, 0, 0]
    assert next_ids[0] == [10, 11, 12, 13, 30, 31, MASK, MASK]
    assert next_ids[1] == [20, 21, 22, 23, MASK, MASK, 25, 26]
    assert next_ids[2] == [24, 7, 8, 9]
    assert next_ids[3] == [5, 6, 27, MASK]
    assert batch.input_ids.tolist() == (
        next_ids[0] + next_ids[1] + next_ids[2] + next_ids[3]
    )
    assert all(s is not None for s in states)
    assert [s.m0 for s in states] == [4, 4, 1, 2]
    assert [s.t for s in states] == [1, 1, 1, 1]


def test_confirm_fuse_yaml_enabled():
    import yaml

    root = os.path.join(
        os.path.dirname(os.path.abspath(__file__)),
    )
    for name in ("op_hybrid_canvas.yaml", "hybrid_qwen_canvas.yaml"):
        with open(os.path.join(root, name)) as f:
            cfg = yaml.safe_load(f)
        assert cfg.get("confirm_fuse") is True, name


if __name__ == "__main__":
    tests = [
        (name, fn)
        for name, fn in sorted(globals().items())
        if name.startswith("test_")
    ]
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
