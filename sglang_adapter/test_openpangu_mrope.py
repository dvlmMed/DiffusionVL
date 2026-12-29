#!/usr/bin/env python
"""CPU unit tests for openPangu MRoPE correctness in the SGLang adapter.

HF openPangu builds cos/sin per rotary lane from the axis chosen by
``get_mrope_interleaved_id_list`` (rarest-first) and rotates with
``rotate_half`` (NeoX half-split).  These tests compare
``OpenPanguMRotaryEmbedding.forward_native`` against a direct port of the HF
formula.  On CUDA the same math goes through ``triton_mrope_fused`` with the
glm axis map; run with CUDA_VISIBLE_DEVICES=0 to also check the kernel bit for
bit against ``forward_native``.

Run with:

    CUDA_VISIBLE_DEVICES="" /public/users/xuemaixuan/envs/sglang-venv/bin/python \
        sglang_adapter/test_openpangu_mrope.py
"""

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import torch

# The CPU-only test environment still triggers sglang's CUDA path check that
# imports ``vllm._custom_ops.rotary_embedding``; stub it since forward_native
# never calls it.
if not torch.cuda.is_available():
    import types

    _vllm = sys.modules.setdefault("vllm", types.ModuleType("vllm"))
    _ops = sys.modules.setdefault("vllm._custom_ops", types.ModuleType("vllm._custom_ops"))
    _ops.rotary_embedding = None
    _vllm._custom_ops = _ops

from sglang_adapter.openpangu_vl import (
    OpenPanguMRotaryEmbedding,
    _mrope_lane_axes,
)

HEAD = 128
ROT = 128
SECTION = [10, 27, 27]
BASE = 64_000_000.0
MAXPOS = 32768


def hf_reference(positions, q, k):
    """Port of HF OpenPanguVLRotaryEmbedding.forward + rotate_half."""
    half = ROT // 2
    inv_freq = 1.0 / (BASE ** (torch.arange(0, ROT, 2, dtype=torch.float32) / ROT))
    pos = positions.to(torch.float32)                    # (3, T)
    lanes = torch.tensor(_mrope_lane_axes(*SECTION) * 2)
    dims = torch.arange(ROT)
    # HF: emb[j] = cat(freqs, freqs)[j] = pos[lanes[j]] * inv_freq[j % half]
    ang = pos[lanes] * inv_freq[dims % (ROT // 2)][:, None]  # (ROT, T)
    cos = ang.cos().t()                                       # (T, ROT)
    sin = ang.sin().t()

    def rotate_half(x):
        return torch.cat((-x[..., half:], x[..., :half]), dim=-1)

    def apply(x):
        shape = x.shape
        x = x.view(shape[0], -1, HEAD)
        rot = x[..., :ROT] * cos.unsqueeze(1) + rotate_half(x[..., :ROT]) * sin.unsqueeze(1)
        return torch.cat((rot, x[..., ROT:]), dim=-1).reshape(shape)

    return apply(q), apply(k)


def old_sglang_reference(positions, q):
    """The previous (incorrect) path: contiguous sections + GPT-J pairing."""
    half = ROT // 2
    inv_freq = 1.0 / (BASE ** (torch.arange(0, ROT, 2, dtype=torch.float32) / ROT))
    cos = torch.empty(positions.shape[1], half)
    sin = torch.empty(positions.shape[1], half)
    for t in range(positions.shape[1]):
        for i in range(half):
            axis = 0 if i < SECTION[0] else (1 if i < SECTION[0] + SECTION[1] else 2)
            ang = positions[axis, t].float() * inv_freq[i]
            cos[t, i] = torch.cos(ang)
            sin[t, i] = torch.sin(ang)
    shape = q.shape
    x = q.view(shape[0], -1, HEAD)[..., :ROT]
    x1, x2 = x[..., ::2], x[..., 1::2]
    out = torch.empty_like(x)
    out[..., ::2] = x1 * cos.unsqueeze(1) - x2 * sin.unsqueeze(1)
    out[..., 1::2] = x2 * cos.unsqueeze(1) + x1 * sin.unsqueeze(1)
    return out.reshape(shape[0], -1, ROT)


def make_emb():
    return OpenPanguMRotaryEmbedding(HEAD, ROT, MAXPOS, BASE, False, torch.float32, SECTION)


def test_forward_native_matches_hf():
    torch.manual_seed(0)
    emb = make_emb()
    T = 7
    q = torch.randn(T, 4 * HEAD)
    k = torch.randn(T, 2 * HEAD)
    positions = torch.tensor(
        [
            [1, 1, 1, 1, 1, 5, 5],
            [0, 0, 0, 1, 2, 5, 5],
            [0, 1, 2, 3, 4, 5, 5],
        ],
        dtype=torch.long,
    )
    q_ref, k_ref = hf_reference(positions, q.clone(), k.clone())
    q_out, k_out = emb.forward_native(positions, q.clone(), k.clone())
    max_diff = max(
        float((q_out - q_ref).abs().max()), float((k_out - k_ref).abs().max())
    )
    assert max_diff < 1e-4, f"native vs HF max diff {max_diff}"
    # The old contiguous + GPT-J path really was different.
    old = old_sglang_reference(positions, q.clone())
    old_diff = float((old - q_ref.view(q.shape[0], -1, HEAD)[..., :ROT]).abs().max())
    assert old_diff > 0.1, f"old reference unexpectedly close: {old_diff}"
    print(f"PASS test_forward_native_matches_hf (max_diff={max_diff:.2e}, old_diff={old_diff:.2f})")


def test_forward_native_1d_text():
    torch.manual_seed(1)
    emb = make_emb()
    T = 6
    q = torch.randn(T, 3 * HEAD)
    k = torch.randn(T, HEAD)
    pos = torch.arange(100, 100 + T)
    q_out, k_out = emb.forward_native(pos, q.clone(), k.clone())
    # 1D positions = plain NeoX RoPE; equivalent to 2D positions with t=h=w.
    pos2 = pos[None, :].expand(3, T).contiguous()
    q_ref, k_ref = hf_reference(pos2, q.clone(), k.clone())
    d = max(float((q_out - q_ref).abs().max()), float((k_out - k_ref).abs().max()))
    assert d < 1e-4, f"1d vs HF max diff {d}"
    print(f"PASS test_forward_native_1d_text (max_diff={d:.2e})")


def test_forward_cuda_triton_matches_native():
    if not torch.cuda.is_available():
        print("SKIP test_forward_cuda_triton_matches_native (no CUDA)")
        return
    torch.manual_seed(2)
    emb = make_emb()
    T = 7
    q_cpu = torch.randn(T, 4 * HEAD)
    k_cpu = torch.randn(T, 2 * HEAD)
    positions = torch.tensor(
        [
            [1, 1, 1, 1, 1, 5, 5],
            [0, 0, 0, 1, 2, 5, 5],
            [0, 1, 2, 3, 4, 5, 5],
        ],
        dtype=torch.long,
    )
    q_ref, k_ref = hf_reference(positions, q_cpu.clone(), k_cpu.clone())
    emb_gpu = emb.to("cuda", dtype=torch.float32)
    q_gpu = q_cpu.cuda()
    k_gpu = k_cpu.cuda()
    q_out, k_out = emb_gpu.forward_cuda(positions.cuda(), q_gpu, k_gpu)
    d = max(float((q_out.cpu() - q_ref).abs().max()), float((k_out.cpu() - k_ref).abs().max()))
    assert d < 1e-4, f"triton vs HF max diff {d}"
    print(f"PASS test_forward_cuda_triton_matches_native (max_diff={d:.2e})")


def test_rope_parameters_config_fallback():
    """New checkpoints carry text_config.rope_parameters instead of rope_scaling."""
    import json
    import tempfile
    from types import SimpleNamespace

    from sglang_adapter.openpangu_vl import _build_text_config

    with tempfile.TemporaryDirectory() as d:
        text_cfg = {
            "hidden_size": 4096,
            "num_hidden_layers": 34,
            "num_attention_heads": 32,
            "num_key_value_heads": 8,
            "intermediate_size": 12800,
            "vocab_size": 153376,
            "rope_theta": 64000000.0,
            "rope_parameters": {
                "rope_type": "default",
                "type": "default",
                "mrope_section": [10, 27, 27],
                "mrope_interleaved": True,
                "rope_theta": 64000000.0,
            },
        }
        with open(os.path.join(d, "config.json"), "w") as f:
            json.dump({"text_config": text_cfg}, f)
        cfg = SimpleNamespace(text_config=text_cfg, _name_or_path=d)
        built = _build_text_config(cfg)
        assert built._sgl_mrope_section == [10, 27, 27]
        assert built._sgl_rope_theta == 64000000.0
        assert built.rope_scaling["mrope_section"] == [10, 27, 27]
        assert built.rope_scaling["mrope_interleaved"] is True
    print("PASS test_rope_parameters_config_fallback")


def test_image_marker_normalization():
    """Literal <image> (MedEvalKit/chat template) must expand like HF processor."""
    from types import SimpleNamespace

    from sglang_adapter.openpangu_processor import OpenPanguVLImageProcessor

    class DummyTok:
        def __init__(self):
            self.last = None

        def __call__(self, text):
            self.last = text
            return {"input_ids": [1, 2, 3]}

    tok = DummyTok()
    dummy = SimpleNamespace(_processor=tok)
    ids = OpenPanguVLImageProcessor._tokenize(dummy, "A<image>B")
    assert ids == [1, 2, 3]
    assert tok.last == "A[unused18][unused19][unused20]B"
    OpenPanguVLImageProcessor._tokenize(dummy, "A[unused18][unused19][unused20]B")
    assert tok.last == "A[unused18][unused19][unused20]B"
    print("PASS test_image_marker_normalization")


if __name__ == "__main__":
    test_forward_native_matches_hf()
    test_forward_native_1d_text()
    test_forward_cuda_triton_matches_native()
    test_rope_parameters_config_fallback()
    test_image_marker_normalization()
    print("ALL PASS")
