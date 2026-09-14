#!/usr/bin/env python3
"""Convert a Qwen3-VL checkpoint to the AR2Diffusion layout.

Accepted sources (any standard HF Qwen3-VL layout, i.e. tensor keys
`model.language_model.*` / `model.visual.*`):
  - ms-swift full-SFT trainer checkpoints (sharded + index + trainer files)
  - original Hugging Face checkpoints, local or hub repo id (e.g. Qwen/Qwen3-VL-2B-Instruct;
    may be a single non-sharded model.safetensors)

Pipeline (same one proven on Qwen3-VL-8B-LLM-SFT-1ep/3ep and the Instruct base):
  1. verify source tensor keys classify cleanly into the Qwen3-VL layout
  2. scripts/diffusionvl_prepare/convert_qwen3vl_to_diffusionvl.py --emit-sidecars
  3. scripts/diffusionvl_prepare/add_self_contained_to_ckpt.py (custom code + auto_map)
  4. backfill tokenizer_config fields some trainers omit (no-op for full HF configs)
  5. assert the result is structurally identical to the reference AR2Diffusion ckpt

Run with the DiffusionVL venv python. Use --check-only to just validate a source.
"""
import argparse
import json
import os
import subprocess
import sys

REPO = "/public/xuemaixuan/codes/DiffusionVL"
PREP = f"{REPO}/scripts/diffusionvl_prepare"
REF_CKPT = "/home/noah/workspace/xuemaixuan/data/dvlm/ckpt/Qwen3-VL-8B-Instruct-AR2Diffusion"

# Tensor counts of the 8B model; other sizes (2B/4B) only trigger a warning.
EXPECTED_8B = {"language": 398, "vision_tower": 327, "deepstack": 18, "merger": 6, "lm_head": 1}


def list_source_keys(source):
    """Return tensor keys from the index if present, else from safetensors headers."""
    index_path = os.path.join(source, "model.safetensors.index.json")
    if os.path.isfile(index_path):
        return list(json.load(open(index_path))["weight_map"].keys())
    st_files = sorted(f for f in os.listdir(source) if f.endswith(".safetensors"))
    if not st_files:
        sys.exit(f"FAIL: no model.safetensors.index.json and no *.safetensors in {source}")
    from safetensors import safe_open
    keys = []
    for f in st_files:
        with safe_open(os.path.join(source, f), framework="pt") as fh:
            keys.extend(fh.keys())
    return keys


def classify(source):
    from collections import Counter
    c = Counter()
    for k in list_source_keys(source):
        if k.startswith("model.language_model."): c["language"] += 1
        elif k.startswith("model.visual.merger."): c["merger"] += 1
        elif k.startswith("model.visual.deepstack_merger_list."): c["deepstack"] += 1
        elif k.startswith("model.visual."): c["vision_tower"] += 1
        elif k.startswith("lm_head."): c["lm_head"] += 1
        else: c["UNMATCHED:" + k] += 1
    return c


def resolve_source(src):
    """Local dir passes through; anything else is treated as a hub repo id."""
    if os.path.isdir(src):
        return src
    from huggingface_hub import snapshot_download
    print(f"'{src}' is not a local dir — downloading from the HF hub "
          f"(honors HF_ENDPOINT={os.environ.get('HF_ENDPOINT', '<default>')})")
    return snapshot_download(src)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", required=True, help="HF Qwen3-VL ckpt dir or hub repo id (ms-swift output works as-is)")
    ap.add_argument("--dest", required=True, help="output AR2Diffusion ckpt dir")
    ap.add_argument("--ref", default=REF_CKPT, help="reference AR2Diffusion ckpt for backfill")
    ap.add_argument("--check-only", action="store_true")
    args = ap.parse_args()

    src = resolve_source(args.src)
    c = classify(src)
    unmatched = [k for k in c if k.startswith("UNMATCHED")]
    print("key classification:", dict(c))
    if unmatched:
        sys.exit(f"FAIL: {len(unmatched)} unmatched keys, e.g. {unmatched[:3]} — not a standard HF "
                 f"Qwen3-VL layout (needs model.language_model.*/model.visual.* keys)")
    if {k: c.get(k, 0) for k in EXPECTED_8B} != EXPECTED_8B:
        print(f"NOTE: counts differ from the 8B reference {EXPECTED_8B} — assuming another "
              f"model size (2B/4B) and continuing; layout check above is what gates correctness")
    if args.check_only:
        print("check-only: source layout OK")
        return

    if os.path.exists(args.dest):
        sys.exit(f"FAIL: dest already exists: {args.dest}")

    for step in (
        [sys.executable, f"{PREP}/convert_qwen3vl_to_diffusionvl.py",
         "--source_path", src, "--dest_path", args.dest, "--emit-sidecars"],
        [sys.executable, f"{PREP}/add_self_contained_to_ckpt.py",
         "--ckpt_path", args.dest, "--variant", "qwen3vl", "--backfill_from", args.ref],
    ):
        print(">>", " ".join(step))
        subprocess.run(step, check=True)

    # Some trainers (ms-swift) write a minimal tokenizer_config; restore missing fields
    # from the reference. Original HF ckpts already have them — this is a no-op there.
    tc_path = os.path.join(args.dest, "tokenizer_config.json")
    ref_tc = json.load(open(os.path.join(args.ref, "tokenizer_config.json")))
    tc = json.load(open(tc_path))
    backfilled = []
    for k in ("added_tokens_decoder", "additional_special_tokens", "add_bos_token"):
        if k not in tc and k in ref_tc:
            tc[k] = ref_tc[k]
            backfilled.append(k)
    json.dump(tc, open(tc_path, "w"), indent=2, ensure_ascii=False)
    print("tokenizer_config backfilled:", backfilled or "(nothing — source already complete)")

    # Final assertions: everything the training pipeline relies on.
    cfg = json.load(open(os.path.join(args.dest, "config.json")))
    assert cfg["model_type"] == "diffusionvl_qwen3vl", cfg.get("model_type")
    assert cfg["architectures"] == ["DiffusionVLQwen3VLForCausalLM"]
    assert cfg.get("use_mm_proj") is True and cfg.get("mm_projector_type") == "qwen3_merger"
    assert "auto_map" in cfg and any("bd3lm" in k for k in cfg)

    idx = json.load(open(os.path.join(args.dest, "model.safetensors.index.json")))
    files = set(idx["weight_map"].values())
    size = sum(os.path.getsize(os.path.join(args.dest, f)) for f in files)
    assert abs(size - idx["metadata"]["total_size"]) < 1e6, "index size mismatch"

    for f in ("modeling_diffusionvl_qwen3_vl.py", "configuration_diffusionvl_qwen3_vl.py",
              "processing_diffusionvl_qwen3_vl.py", "vision_tower.safetensors",
              "projector.safetensors", "deepstack_merger.safetensors", "vision_config.json"):
        assert os.path.isfile(os.path.join(args.dest, f)), f"missing {f}"

    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(args.dest, trust_remote_code=True)
    assert tok.eos_token_id == 151645
    assert tok.decode([151655]) == "<|image_pad|>" and tok.decode([151656]) == "<|video_pad|>"

    print(f"\nOK: {len(idx['weight_map'])} tensors, {size/1e9:.2f} GB — AR2Diffusion ckpt ready at {args.dest}")

if __name__ == "__main__":
    main()
