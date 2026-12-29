"""Step-0 experiment: confidence-threshold parallel decoding vs the fixed schedule.

Runs a fixed SLAKE slice through several decoding configurations and records
accuracy, NFEs and wall-clock so the trade-off curve can be plotted.

Usage (one process per GPU):
    CUDA_VISIBLE_DEVICES=0 python exp/tau_sweep.py --shard 0 --num_shards 8
"""

import argparse
import json
import os
import re
import time
from pathlib import Path

import torch
from PIL import Image
from transformers import AutoModelForCausalLM, AutoProcessor

MODEL_PATH = "/public/users/xuemaixuan/codes/DiffusionVL/exp/ckpts/tau"
DATA = "/public/users/xuemaixuan/data/dvlm/dataset/slake_distill_qwen38_no_think.json"
IMAGE_ROOT = "/public/users/rocket/Dataset/dvlm_distill_qwen38"
OUT_DIR = Path("/public/users/xuemaixuan/codes/DiffusionVL/exp/out")

BOXED_RE = re.compile(r"\\boxed\{([^}]*)\}")
SUFFIX = "\nYou may provide brief reasoning. End your response with a concise final answer in \\boxed{}."

# name -> generation kwargs
CONFIGS = {
    "static_s8": dict(remasking_strategy="low_confidence_static", steps=8),
    "static_s4": dict(remasking_strategy="low_confidence_static", steps=4),
    "static_s2": dict(remasking_strategy="low_confidence_static", steps=2),
    "thr_0.95": dict(remasking_strategy="threshold", confidence_threshold=0.95, max_steps=8),
    "thr_0.90": dict(remasking_strategy="threshold", confidence_threshold=0.90, max_steps=8),
    "thr_0.80": dict(remasking_strategy="threshold", confidence_threshold=0.80, max_steps=8),
    "thr_0.70": dict(remasking_strategy="threshold", confidence_threshold=0.70, max_steps=8),
    "thr_0.60": dict(remasking_strategy="threshold", confidence_threshold=0.60, max_steps=8),
    "thr_0.50": dict(remasking_strategy="threshold", confidence_threshold=0.50, max_steps=8),
}


def boxed(text):
    m = BOXED_RE.findall(text or "")
    return m[-1].strip() if m else None


def norm(s):
    return re.sub(r"[^a-z0-9]", "", (s or "").lower())


def pick(n):
    rows = json.loads(Path(DATA).read_text())
    rows = [r for r in rows if r.get("conversations")]
    step = len(rows) / n
    return [rows[int(i * step)] for i in range(n)]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--shard", type=int, default=0)
    ap.add_argument("--num_shards", type=int, default=1)
    ap.add_argument("--num_samples", type=int, default=160)
    ap.add_argument("--gen_length", type=int, default=1024)
    ap.add_argument("--configs", default=",".join(CONFIGS))
    args = ap.parse_args()

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    samples = pick(args.num_samples)
    mine = [s for i, s in enumerate(samples) if i % args.num_shards == args.shard]
    names = [c for c in args.configs.split(",") if c]

    print(f"[shard {args.shard}] {len(mine)}/{len(samples)} samples, {len(names)} configs", flush=True)

    model = AutoModelForCausalLM.from_pretrained(
        MODEL_PATH, trust_remote_code=True, torch_dtype=torch.bfloat16,
        device_map={"": 0}, low_cpu_mem_usage=True,
    )
    model.eval()
    proc = AutoProcessor.from_pretrained(MODEL_PATH, trust_remote_code=True, fix_mistral_regex=True)
    proc.image_processor.min_pixels = 147456
    proc.image_processor.max_pixels = 1048576
    eos_id = model.config.eos_token_id
    dev = next(model.parameters()).device

    out_path = OUT_DIR / f"tau_shard{args.shard}.jsonl"
    done = set()
    if out_path.exists():
        for line in out_path.read_text().splitlines():
            if line.strip():
                r = json.loads(line)
                done.add((r["config"], r["id"]))

    with out_path.open("a", encoding="utf-8") as f:
        for cfg_name in names:
            cfg = CONFIGS[cfg_name]
            for s in mine:
                sid = s.get("id")
                if (cfg_name, sid) in done:
                    continue
                img_path = os.path.join(IMAGE_ROOT, s["image"][0])
                question = s["conversations"][0]["value"].replace("<image>", "").strip()
                gold = s["conversations"][1]["value"]
                rec = {"config": cfg_name, "id": sid, "question": question, "gold": gold}
                try:
                    img = Image.open(img_path).convert("RGB")
                    fmt = [{"role": "user", "content": [{"type": "text", "text": f"<image>\n{question}{SUFFIX}"}]}]
                    text = proc.tokenizer.apply_chat_template(fmt, tokenize=False, add_generation_prompt=True)
                    inp = proc(text=[text], images=[img], return_tensors="pt", padding=True)
                    if int((inp["input_ids"] == -200).sum()) != 1:
                        raise RuntimeError("image placeholder missing")
                    inp = {k: v.to(dev) if hasattr(v, "to") else v for k, v in inp.items()}

                    t0 = time.time()
                    with torch.inference_mode():
                        out = model.generate(
                            inputs=inp["input_ids"], attention_mask=inp.get("attention_mask"),
                            images=inp.get("pixel_values"), image_grid_thws=inp.get("image_grid_thw"),
                            modalities=["image"], gen_length=args.gen_length,
                            temperature=0.0, top_p=1.0, eos_token_id=eos_id, **cfg,
                        )
                    torch.cuda.synchronize()
                    rec["seconds"] = time.time() - t0
                    ids = out[0].tolist()
                    if eos_id in ids:
                        ids = ids[: ids.index(eos_id)]
                    rec["ntokens"] = len(ids)
                    rec["nfe"] = int(getattr(model, "_nfe", -1))
                    txt = proc.decode(ids, skip_special_tokens=True).strip()
                    rec["text"] = txt
                    rec["boxed"] = boxed(txt)
                    rec["gold_boxed"] = boxed(gold)
                    rec["ok"] = (
                        rec["boxed"] is not None
                        and rec["gold_boxed"] is not None
                        and norm(rec["boxed"]) == norm(rec["gold_boxed"])
                    )
                except Exception as exc:  # noqa: BLE001
                    rec["error"] = repr(exc)
                f.write(json.dumps(rec, ensure_ascii=False) + "\n")
                f.flush()
                print(
                    f"[shard {args.shard}] {cfg_name} {sid} ok={rec.get('ok')} "
                    f"nfe={rec.get('nfe')} tok={rec.get('ntokens')} t={rec.get('seconds', 0):.1f}s",
                    flush=True,
                )


if __name__ == "__main__":
    main()
