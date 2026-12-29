"""Alignment test: run the same samples through a checkpoint dir and dump token ids.

Run once against exp/ckpts/orig (HEAD modeling file) and once against
exp/ckpts/tau (patched modeling file), then compare with --compare.
"""
import argparse
import json
import os
import sys
from pathlib import Path

import torch
from PIL import Image

sys.path.insert(0, os.path.dirname(__file__))
from tau_sweep import IMAGE_ROOT, SUFFIX, pick  # noqa: E402

CONFIGS = {
    "static_s8": dict(remasking_strategy="low_confidence_static", steps=8),
    "dynamic_s8": dict(remasking_strategy="low_confidence_dynamic", steps=8),
}


def run(ckpt, out, n, gen_length, configs):
    from transformers import AutoModelForCausalLM, AutoProcessor

    model = AutoModelForCausalLM.from_pretrained(
        ckpt, trust_remote_code=True, torch_dtype=torch.bfloat16,
        device_map={"": 0}, low_cpu_mem_usage=True,
    )
    model.eval()
    proc = AutoProcessor.from_pretrained(ckpt, trust_remote_code=True, fix_mistral_regex=True)
    proc.image_processor.min_pixels = 147456
    proc.image_processor.max_pixels = 1048576
    dev = next(model.parameters()).device
    eos_id = model.config.eos_token_id

    with open(out, "w") as f:
        for cfg_name in configs:
            for s in pick(n):
                question = s["conversations"][0]["value"].replace("<image>", "").strip()
                img = Image.open(os.path.join(IMAGE_ROOT, s["image"][0])).convert("RGB")
                fmt = [{"role": "user", "content": [{"type": "text", "text": f"<image>\n{question}{SUFFIX}"}]}]
                text = proc.tokenizer.apply_chat_template(fmt, tokenize=False, add_generation_prompt=True)
                inp = proc(text=[text], images=[img], return_tensors="pt", padding=True)
                inp = {k: v.to(dev) if hasattr(v, "to") else v for k, v in inp.items()}
                with torch.inference_mode():
                    ids = model.generate(
                        inputs=inp["input_ids"], attention_mask=inp.get("attention_mask"),
                        images=inp.get("pixel_values"), image_grid_thws=inp.get("image_grid_thw"),
                        modalities=["image"], gen_length=gen_length, temperature=0.0, top_p=1.0,
                        eos_token_id=eos_id, **CONFIGS[cfg_name],
                    )[0].tolist()
                f.write(json.dumps({"config": cfg_name, "id": s["id"], "ids": ids}) + "\n")
                f.flush()
                print(cfg_name, s["id"], len(ids), flush=True)


def compare(a_path, b_path):
    load = lambda p: {(r["config"], r["id"]): r["ids"] for r in map(json.loads, open(p))}
    a, b = load(a_path), load(b_path)
    keys = sorted(set(a) & set(b))
    missing = set(a) ^ set(b)
    if missing:
        print(f"Missing results for {len(missing)} pairs")
    bad = 0
    for k in keys:
        if a[k] != b[k]:
            bad += 1
            first = next((i for i, (x, y) in enumerate(zip(a[k], b[k])) if x != y), min(len(a[k]), len(b[k])))
            print(f"MISMATCH {k} first diff at {first}")
    print(f"compared {len(keys)} pairs, identical {len(keys) - bad}, mismatched {bad}")
    return bool(keys) and not missing and bad == 0


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt")
    ap.add_argument("--out")
    ap.add_argument("--n", type=int, default=20)
    ap.add_argument("--gen_length", type=int, default=1024)
    ap.add_argument("--configs", default="static_s8,dynamic_s8")
    ap.add_argument("--compare", nargs=2)
    args = ap.parse_args()
    if args.compare:
        sys.exit(0 if compare(*args.compare) else 1)
    run(args.ckpt, args.out, args.n, args.gen_length, args.configs.split(","))
