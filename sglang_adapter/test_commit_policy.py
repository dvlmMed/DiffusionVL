"""CPU unit tests for the LowConfidence commit policies (mode: threshold|quota).

Run with the sglang venv (imports sglang.srt.dllm):
    CUDA_VISIBLE_DEVICES="" /public/users/xuemaixuan/envs/sglang-venv/bin/python \
        sglang_adapter/test_commit_policy.py
"""
import sys
import types
from types import SimpleNamespace

import torch


def load_algorithm_module():
    from sglang.srt.dllm.algorithm import low_confidence as mod

    return mod


def make_algorithm(mod, block_size, **cfg):
    config = SimpleNamespace(
        algorithm_config=cfg,
        block_size=block_size,
        mask_id=15,
        first_done_first_out_mode=True,
    )
    return mod.LowConfidence(config)


def make_batch(block_size, ids_rows, prompt_mask=None):
    ids = torch.tensor(ids_rows, dtype=torch.long)
    batch = SimpleNamespace(
        batch_size=len(ids_rows),
        input_ids=ids.view(-1).clone(),
        dllm_prompt_mask=prompt_mask,
    )
    return batch


def make_logits(block_size, vocab=16, reverse=False):
    """Deterministic logits with *distinct* confidences: block position j's
    argmax is token j and positions 0.. block_size-1 have strictly decreasing
    softmax confidence (increasing after ``reverse``).  Moderate magnitudes are
    used so float32 softmax keeps the differences."""
    base = torch.linspace(-1.0, 1.0, vocab)
    rows = []
    for j in range(block_size):
        row = base.clone()
        row[j] = 3.0 - 0.2 * j  # stays above the base max (1.0) for j < 10
        rows.append(row)
    logits = torch.stack(rows)
    if reverse:
        logits = torch.flip(logits, dims=[0])
    return logits


def run_steps(algo, batch, logits, max_steps=16):
    states = algo.init_step_state(batch)
    history = []
    for _ in range(max_steps):
        before = batch.input_ids.view(batch.batch_size, algo.block_size).clone()
        masks_before = (before == algo.mask_id).any()
        done = algo.step(batch, logits, states)
        after = batch.input_ids.view(batch.batch_size, algo.block_size)
        committed = ((before == algo.mask_id) & (after != algo.mask_id)).nonzero()
        if masks_before:
            history.append(sorted((int(r), int(c)) for r, c in committed))
        if all(done) or not masks_before:
            # ``done`` is evaluated at step entry, so one final no-mask step is
            # expected; it is not part of the commit schedule.
            break
    final = batch.input_ids.view(batch.batch_size, algo.block_size).tolist()
    return history, final


def test_quota_schedule_math(mod):
    assert [mod.quota_schedule(8, 4, t) for t in range(4)] == [2, 2, 2, 2]
    assert [mod.quota_schedule(5, 4, t) for t in range(4)] == [2, 1, 1, 1]
    assert [mod.quota_schedule(3, 8, t) for t in range(3)] == [1, 1, 1]
    assert [mod.quota_schedule(8, 8, t) for t in range(8)] == [1] * 8
    assert [mod.quota_schedule(4, 2, t) for t in range(2)] == [2, 2]
    assert [mod.quota_schedule(1, 1, 0)] == [1]


def test_topk_selection(mod):
    confidence = torch.tensor([[0.9, 0.8, 0.7, 0.6, 0.5]])
    is_mask = torch.tensor([[True, False, True, True, False]])
    sel = mod.select_topk_by_rank(confidence, is_mask, [2])
    assert sel.tolist() == [[True, False, True, False, False]]
    sel = mod.select_topk_by_rank(confidence, is_mask, [3])
    assert sel.tolist() == [[True, False, True, True, False]]


def test_threshold_mode_unchanged(mod):
    algo = make_algorithm(mod, 8, threshold=1.0)
    batch = make_batch(8, [[15] * 8])
    logits = make_logits(8)
    history, final = run_steps(algo, batch, logits)
    # threshold=1.0 never passes; the top-1 fallback commits exactly one
    # position per step, in confidence order 0,1,2,...,7.
    assert history == [[(0, j)] for j in range(8)]
    assert final == [[0, 1, 2, 3, 4, 5, 6, 7]]


def test_quota_equivalence_block8(mod):
    """steps == block_size must reproduce the threshold=1.0 trajectory exactly."""
    logits = make_logits(8)
    ref = make_algorithm(mod, 8, threshold=1.0)
    ref_batch = make_batch(8, [[15] * 8])
    ref_hist, ref_final = run_steps(ref, ref_batch, logits)

    algo = make_algorithm(mod, 8, mode="quota", steps=8)
    batch = make_batch(8, [[15] * 8])
    hist, final = run_steps(algo, batch, logits)
    assert hist == ref_hist
    assert final == ref_final


def test_quota_equivalence_block4(mod):
    logits = make_logits(4)
    ref = make_algorithm(mod, 4, threshold=1.0)
    ref_hist, ref_final = run_steps(ref, make_batch(4, [[15] * 4]), logits)

    algo = make_algorithm(mod, 4, mode="quota", steps=4)
    hist, final = run_steps(algo, make_batch(4, [[15] * 4]), logits)
    assert hist == ref_hist
    assert final == ref_final


def test_quota_schedule_block8_steps4(mod):
    algo = make_algorithm(mod, 8, mode="quota", steps=4)
    batch = make_batch(8, [[15] * 8])
    history, final = run_steps(algo, batch, make_logits(8))
    assert [len(h) for h in history] == [2, 2, 2, 2]
    # Confidence order is 0..7, so step 0 commits {0,1}, step 1 {2,3}, ...
    assert [sorted(c for _, c in h) for h in history] == [[0, 1], [2, 3], [4, 5], [6, 7]]


def test_quota_schedule_block4_steps2(mod):
    algo = make_algorithm(mod, 4, mode="quota", steps=2)
    batch = make_batch(4, [[15] * 4])
    history, final = run_steps(algo, batch, make_logits(4))
    assert [len(h) for h in history] == [2, 2]
    assert final == [[0, 1, 2, 3]]


def test_quota_straddling_block(mod):
    """A block that starts with prompt-prefilled positions: m0=5, steps=4."""
    algo = make_algorithm(mod, 8, mode="quota", steps=4)
    ids = [[3, 4, 5, 15, 15, 15, 15, 15]]
    prompt_mask = torch.tensor([[True, True, True, False, False, False, False, False]])
    batch = make_batch(8, ids, prompt_mask=prompt_mask)
    history, final = run_steps(algo, batch, make_logits(8))
    assert [len(h) for h in history] == [2, 1, 1, 1]
    # Prompt positions must never be overwritten; commits land on positions
    # 3..7 in confidence order and write their own argmax token (= position).
    assert final == [[3, 4, 5, 3, 4, 5, 6, 7]]


def test_commit_k_override(mod):
    algo = make_algorithm(mod, 8, mode="quota", steps=8, commit_k=3)
    batch = make_batch(8, [[15] * 5 + [1, 2, 3]])
    history, final = run_steps(algo, batch, make_logits(8))
    assert [len(h) for h in history] == [3, 2]


def test_batch_rows_independent(mod):
    """Row 1 has reversed confidences and must follow its own top-k order."""
    algo = make_algorithm(mod, 4, mode="quota", steps=2)
    batch = make_batch(4, [[15] * 4, [15] * 4])
    logits = torch.stack(
        [make_logits(4), make_logits(4, reverse=True)]
    ).view(8, 16)
    states = algo.init_step_state(batch)
    algo.step(batch, logits, states)
    ids = batch.input_ids.view(2, 4)
    # Row 0: top-2 by confidence = positions {0,1} -> tokens 0,1.
    assert ids[0].tolist() == [0, 1, 15, 15]
    # Row 1: reversed confidences -> top-2 = positions {3,2}; their argmax
    # tokens are 0 (pos 3) and 1 (pos 2).
    assert ids[1].tolist() == [15, 15, 1, 0]


def test_hybrid_union(mod):
    """hybrid = threshold commits UNION quota floor; never fewer than k."""
    logits = make_logits(4)  # confidences ~0.52/0.47/0.42/0.37

    # threshold impossible -> pure quota floor (steps=2 -> k=2 each step).
    algo = make_algorithm(mod, 4, mode="hybrid", threshold=1.1, steps=2)
    history, final = run_steps(algo, make_batch(4, [[15] * 4]), logits)
    assert [len(h) for h in history] == [2, 2]

    # threshold=0.5 passes exactly one position, floor still guarantees 2.
    algo = make_algorithm(mod, 4, mode="hybrid", threshold=0.5, steps=2)
    history, _ = run_steps(algo, make_batch(4, [[15] * 4]), logits)
    assert [len(h) for h in history] == [2, 2]

    # threshold=0.0 passes everything -> union commits the whole block at once.
    algo = make_algorithm(mod, 4, mode="hybrid", threshold=0.0, steps=4)
    history, final = run_steps(algo, make_batch(4, [[15] * 4]), logits)
    assert [len(h) for h in history] == [4]
    assert final == [[0, 1, 2, 3]]


def test_validation_errors(mod):
    for kwargs in (
        {"mode": "bogus"},
        {"mode": "quota", "steps": 0},
        {"mode": "quota", "steps": 9},
        {"mode": "quota", "steps": 4, "commit_k": 0},
    ):
        try:
            make_algorithm(mod, 8, **kwargs)
        except ValueError:
            continue
        raise AssertionError(f"expected ValueError for {kwargs}")


def main():
    mod = load_algorithm_module()
    tests = [
        v for k, v in sorted(globals().items())
        if k.startswith("test_") and callable(v)
    ]
    for t in tests:
        t(mod)
        print(f"PASS {t.__name__}")
    print(f"{len(tests)} tests passed")


if __name__ == "__main__":
    main()
