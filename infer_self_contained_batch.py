"""Batch self-contained inference. Loads the model once, writes jsonl incrementally."""

import argparse
import json
import os
import re
import time
from pathlib import Path

import torch
from PIL import Image
from transformers import AutoModelForCausalLM, AutoProcessor


BOXED_RE = re.compile(r"\\boxed\{([A-Za-z0-9]+)\}")
QWEN_IMAGE_PLACEHOLDER = "<|vision_start|><|image_pad|><|vision_end|>"
# openPangu-VL's chat template renders an image as [unused18][unused19][unused20].
OPENPANGU_IMAGE_PLACEHOLDER = "[unused18][unused19][unused20]"
LLAVA_IMAGE_PLACEHOLDER = "<image>"
IMAGE_TOKEN_INDEX = -200


def extract_question(human_value: str) -> str:
    text = human_value.replace("<image>", "").strip()
    return text


def extract_boxed(text: str):
    matches = BOXED_RE.findall(text or "")
    return matches[-1] if matches else None


def pick_samples(rows, n: int):
    if len(rows) <= n:
        return rows
    step = len(rows) / n
    return [rows[int(i * step)] for i in range(n)]


def normalize_image_placeholder(text: str) -> str:
    """Convert the chat template's image marker to the placeholder expected by DiffusionVL."""
    return text.replace(QWEN_IMAGE_PLACEHOLDER, LLAVA_IMAGE_PLACEHOLDER).replace(
        OPENPANGU_IMAGE_PLACEHOLDER, LLAVA_IMAGE_PLACEHOLDER
    )


def infer_one(model, processor, device, image_path, question, gen_length, steps, temperature):
    image = Image.open(image_path).convert("RGB")
    messages = [
        {"role": "user", "content": [{"type": "image"}, {"type": "text", "text": question}]},
    ]
    text = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    text = normalize_image_placeholder(text)
    if text.count(LLAVA_IMAGE_PLACEHOLDER) != 1:
        raise ValueError("Expected exactly one <image> placeholder in the inference prompt")
    inputs = processor(text=[text], images=[image], return_tensors="pt", padding=True)
    if int((inputs["input_ids"] == IMAGE_TOKEN_INDEX).sum()) != 1:
        raise ValueError("Processor did not convert <image> to IMAGE_TOKEN_INDEX=-200")
    inputs = {k: v.to(device) if hasattr(v, "to") else v for k, v in inputs.items()}
    with torch.inference_mode():
        output_ids = model.generate(
            inputs=inputs["input_ids"],
            attention_mask=inputs.get("attention_mask"),
            images=inputs.get("pixel_values"),
            image_grid_thws=inputs.get("image_grid_thw"),
            modalities=["image"],
            gen_length=gen_length,
            steps=steps,
            temperature=temperature,
            remasking_strategy="low_confidence_static",
        )
    return processor.decode(output_ids[0], skip_special_tokens=True).strip()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model_path", required=True)
    parser.add_argument("--data_path", required=True)
    parser.add_argument(
        "--output_path",
        default=None,
        help="JSONL path. Default: <model_path>/infer/infer{n}_gen{gen_length}.jsonl",
    )
    parser.add_argument("--num_samples", type=int, default=100)
    parser.add_argument("--gen_length", type=int, default=128)
    parser.add_argument("--steps", type=int, default=32)
    parser.add_argument("--temperature", type=float, default=0.0)
    args = parser.parse_args()
    if args.output_path is None:
        infer_dir = Path(args.model_path) / "infer"
        infer_dir.mkdir(parents=True, exist_ok=True)
        args.output_path = str(infer_dir / f"infer{args.num_samples}_gen{args.gen_length}.jsonl")

    rows = json.loads(Path(args.data_path).read_text())
    samples = pick_samples(rows, args.num_samples)
    print(f"Loaded {len(rows)} rows, picked {len(samples)}", flush=True)

    print(f"Loading model from {args.model_path} ...", flush=True)
    model = AutoModelForCausalLM.from_pretrained(
        args.model_path,
        trust_remote_code=True,
        torch_dtype=torch.bfloat16,
        device_map="cuda:0" if torch.cuda.is_available() else None,
        low_cpu_mem_usage=True,
    )
    model.eval()
    processor = AutoProcessor.from_pretrained(args.model_path, trust_remote_code=True, fix_mistral_regex=True)
    device = next(model.parameters()).device

    out_path = Path(args.output_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    done_ids = set()
    if out_path.exists():
        for line in out_path.read_text().splitlines():
            if line.strip():
                done_ids.add(json.loads(line)["id"])

    n_ok = n_fail = n_match = n_boxed = 0
    t0 = time.time()
    with out_path.open("a", encoding="utf-8") as fout:
        for i, row in enumerate(samples, 1):
            sid = row.get("id", str(i))
            if sid in done_ids:
                print(f"[{i}/{len(samples)}] skip {sid}", flush=True)
                continue
            image_path = row["image"]
            question = extract_question(row["conversations"][0]["value"])
            gt = row["conversations"][1]["value"]
            gt_box = extract_boxed(gt)
            rec = {
                "id": sid,
                "image": image_path,
                "question": question,
                "gt": gt,
                "gt_boxed": gt_box,
            }
            try:
                if not os.path.isfile(image_path):
                    raise FileNotFoundError(image_path)
                pred = infer_one(
                    model, processor, device, image_path, question,
                    args.gen_length, args.steps, args.temperature,
                )
                pred_box = extract_boxed(pred)
                rec["pred"] = pred
                rec["pred_boxed"] = pred_box
                rec["ok"] = True
                n_ok += 1
                if pred_box:
                    n_boxed += 1
                    if gt_box and pred_box.upper() == gt_box.upper():
                        n_match += 1
            except Exception as e:
                rec["pred"] = ""
                rec["pred_boxed"] = None
                rec["ok"] = False
                rec["error"] = repr(e)
                n_fail += 1
            fout.write(json.dumps(rec, ensure_ascii=False) + "\n")
            fout.flush()
            elapsed = time.time() - t0
            print(
                f"[{i}/{len(samples)}] ok={n_ok} fail={n_fail} boxed={n_boxed} "
                f"match={n_match} {elapsed:.0f}s | {sid} | pred_box={rec.get('pred_boxed')} gt={gt_box}",
                flush=True,
            )

    print(
        f"Done. ok={n_ok} fail={n_fail} boxed={n_boxed} match={n_match}/{n_boxed or n_ok} "
        f"wrote {out_path}",
        flush=True,
    )


if __name__ == "__main__":
    main()
