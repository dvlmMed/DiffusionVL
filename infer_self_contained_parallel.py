"""GPU-batched self-contained inference for DiffusionVL (Qwen3-VL / Qwen3.5 / openPangu-VL).

Unlike infer_self_contained_batch.py (one generate per sample), this script
packs several samples into a single BD3-LM generate() call.

BD3-LM uses one shared prompt_len for the whole tensor, so samples are first
grouped by fused prompt length (text tokens with <image> expanded to vision
tokens). Only equal-length items share a batch. Generation stops when every
row has emitted EOS; each row is also clipped at its EOS token (<|im_end|> for Qwen,
[unused10] for openPangu) after decoding.
"""

import argparse
import json
import os
import re
import sys
import time
from collections import defaultdict
from pathlib import Path
from typing import List, Optional

import torch
from PIL import Image
from transformers import AutoModelForCausalLM, AutoProcessor


BOXED_RE = re.compile(r"\\boxed\{([A-Za-z0-9]+)\}")
QWEN_IMAGE_PLACEHOLDER = "<|vision_start|><|image_pad|><|vision_end|>"
# openPangu-VL's chat template renders an image as [unused18][unused19][unused20].
OPENPANGU_IMAGE_PLACEHOLDER = "[unused18][unused19][unused20]"
LLAVA_IMAGE_PLACEHOLDER = "<image>"
IMAGE_TOKEN_INDEX = -200
DEFAULT_EOS_TOKEN_ID = 151645


def extract_question(human_value: str) -> str:
    return human_value.replace("<image>", "").strip()


def extract_boxed(text: str):
    matches = BOXED_RE.findall(text or "")
    return matches[-1] if matches else None


def pick_samples(rows, n: int):
    if len(rows) <= n:
        return rows
    step = len(rows) / n
    return [rows[int(i * step)] for i in range(n)]


def normalize_image_placeholder(text: str) -> str:
    return text.replace(QWEN_IMAGE_PLACEHOLDER, LLAVA_IMAGE_PLACEHOLDER).replace(
        OPENPANGU_IMAGE_PLACEHOLDER, LLAVA_IMAGE_PLACEHOLDER
    )


def tokenizer_image_token(prompt, tokenizer, image_token_index=IMAGE_TOKEN_INDEX):
    prompt_chunks = [tokenizer(chunk).input_ids for chunk in prompt.split(LLAVA_IMAGE_PLACEHOLDER)]

    def insert_separator(chunks, sep):
        return [ele for sublist in zip(chunks, [sep] * len(chunks)) for ele in sublist][:-1]

    input_ids = []
    offset = 0
    if prompt_chunks and prompt_chunks[0] and prompt_chunks[0][0] == tokenizer.bos_token_id:
        offset = 1
        input_ids.append(prompt_chunks[0][0])
    for chunk in insert_separator(prompt_chunks, [image_token_index] * (offset + 1)):
        input_ids.extend(chunk[offset:])
    return input_ids


def resolve_image_path(image_field, image_folder: Optional[str]) -> str:
    if isinstance(image_field, (list, tuple)):
        image_field = image_field[0]
    path = str(image_field)
    if image_folder and not os.path.isabs(path):
        return os.path.join(image_folder, path)
    return path


def build_prompt(processor, question: str) -> str:
    messages = [
        {"role": "user", "content": [{"type": "image"}, {"type": "text", "text": question}]},
    ]
    text = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    text = normalize_image_placeholder(text)
    if text.count(LLAVA_IMAGE_PLACEHOLDER) != 1:
        raise ValueError("Expected exactly one <image> placeholder in the inference prompt")
    return text


def fused_prompt_length(processor, text: str, image: Image.Image, spatial_merge_size: int) -> int:
    """Length of the multimodal prompt after replacing <image> with vision tokens."""
    # Tokenize exactly like the loaded processor does: it knows its own image
    # wrapper (e.g. openPangu's [vision_start, -200, vision_end]), so the length
    # used for bucketing equals the length the processor really produces.
    processor_module = sys.modules.get(type(processor).__module__)
    processor_tokenize = getattr(processor_module, "tokenizer_image_token", None) or tokenizer_image_token
    token_ids = processor_tokenize(text, processor.tokenizer)
    image_out = processor.image_processor(images=[image], return_tensors="pt")
    n_vis = int(image_out["image_grid_thw"][0].prod().item() // (spatial_merge_size ** 2))
    n_image_tokens = token_ids.count(IMAGE_TOKEN_INDEX)
    if n_image_tokens != 1:
        raise ValueError(f"Expected one IMAGE_TOKEN_INDEX in prompt, got {n_image_tokens}")
    return len(token_ids) - n_image_tokens + n_vis


def clip_at_eos(token_ids, eos_token_id) -> List[int]:
    ids = token_ids.tolist() if hasattr(token_ids, "tolist") else list(token_ids)
    eos_ids = eos_token_id if isinstance(eos_token_id, (list, tuple)) else [eos_token_id]
    cut = None
    for eos_id in eos_ids:
        if eos_id is None:
            continue
        if eos_id in ids:
            idx = ids.index(eos_id)
            cut = idx if cut is None else min(cut, idx)
    return ids[:cut] if cut is not None else ids


def infer_batch(model, processor, device, prompts, images, gen_length, steps, temperature):
    inputs = processor(text=prompts, images=images, return_tensors="pt", padding=True)
    n_image_tokens = int((inputs["input_ids"] == IMAGE_TOKEN_INDEX).sum())
    if n_image_tokens != len(prompts):
        raise ValueError(
            f"Expected {len(prompts)} image tokens after processing, got {n_image_tokens}"
        )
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
            eos_token_id=getattr(model.config, "eos_token_id", None) or DEFAULT_EOS_TOKEN_ID,
        )
    eos_id = getattr(model.config, "eos_token_id", None) or DEFAULT_EOS_TOKEN_ID
    decoded = []
    for row in output_ids:
        clipped = clip_at_eos(row, eos_id)
        decoded.append(processor.decode(clipped, skip_special_tokens=True).strip())
    return decoded


def iter_equal_length_batches(items, batch_size: int):
    """Yield lists of prepared samples that share the same fused prompt length."""
    buckets = defaultdict(list)
    for item in items:
        buckets[item["fused_len"]].append(item)
    for length in sorted(buckets):
        bucket = buckets[length]
        for start in range(0, len(bucket), batch_size):
            yield bucket[start : start + batch_size]


def main():
    parser = argparse.ArgumentParser(
        description="DiffusionVL batched (parallel) self-contained inference."
    )
    parser.add_argument("--model_path", required=True)
    parser.add_argument("--data_path", required=True)
    parser.add_argument(
        "--output_path",
        default=None,
        help="JSONL path. Default: <model_path>/infer/infer{n}_gen{gen_length}_bs{batch_size}.jsonl",
    )
    parser.add_argument("--image_folder", default=None, help="Prefix for relative image paths.")
    parser.add_argument("--num_samples", type=int, default=100)
    parser.add_argument("--batch_size", type=int, default=4)
    parser.add_argument("--gen_length", type=int, default=128)
    parser.add_argument("--steps", type=int, default=32)
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument("--device", default="cuda:0" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()
    if args.batch_size < 1:
        raise ValueError("--batch_size must be >= 1")
    if args.output_path is None:
        infer_dir = Path(args.model_path) / "infer"
        infer_dir.mkdir(parents=True, exist_ok=True)
        args.output_path = str(
            infer_dir / f"infer{args.num_samples}_gen{args.gen_length}_bs{args.batch_size}.jsonl"
        )

    rows = json.loads(Path(args.data_path).read_text())
    samples = pick_samples(rows, args.num_samples)
    print(f"Loaded {len(rows)} rows, picked {len(samples)}", flush=True)

    print(f"Loading model from {args.model_path} ...", flush=True)
    model = AutoModelForCausalLM.from_pretrained(
        args.model_path,
        trust_remote_code=True,
        torch_dtype=torch.bfloat16,
        device_map=args.device if args.device != "cpu" else None,
        low_cpu_mem_usage=True,
    )
    model.eval()
    processor = AutoProcessor.from_pretrained(
        args.model_path, trust_remote_code=True, fix_mistral_regex=True
    )
    device = next(model.parameters()).device
    spatial_merge_size = int(
        getattr(getattr(model.config, "vision_config", None), "spatial_merge_size", 2) or 2
    )

    out_path = Path(args.output_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    done_ids = set()
    if out_path.exists():
        for line in out_path.read_text().splitlines():
            if line.strip():
                done_ids.add(json.loads(line)["id"])

    prepared = []
    for i, row in enumerate(samples, 1):
        sid = row.get("id", str(i))
        if sid in done_ids:
            print(f"skip {sid}", flush=True)
            continue
        image_path = resolve_image_path(row.get("image"), args.image_folder)
        question = extract_question(row["conversations"][0]["value"])
        gt = row["conversations"][1]["value"]
        try:
            if not os.path.isfile(image_path):
                raise FileNotFoundError(image_path)
            image = Image.open(image_path).convert("RGB")
            prompt = build_prompt(processor, question)
            fused_len = fused_prompt_length(processor, prompt, image, spatial_merge_size)
        except Exception as exc:
            prepared.append(
                {
                    "id": sid,
                    "image": image_path,
                    "question": question,
                    "gt": gt,
                    "gt_boxed": extract_boxed(gt),
                    "error": repr(exc),
                    "fused_len": None,
                }
            )
            continue
        prepared.append(
            {
                "id": sid,
                "image": image_path,
                "question": question,
                "gt": gt,
                "gt_boxed": extract_boxed(gt),
                "pil": image,
                "prompt": prompt,
                "fused_len": fused_len,
            }
        )

    n_ok = n_fail = n_match = n_boxed = 0
    t0 = time.time()
    failed_upfront = [item for item in prepared if item.get("fused_len") is None]
    runnable = [item for item in prepared if item.get("fused_len") is not None]

    with out_path.open("a", encoding="utf-8") as fout:
        for item in failed_upfront:
            rec = {
                "id": item["id"],
                "image": item["image"],
                "question": item["question"],
                "gt": item["gt"],
                "gt_boxed": item["gt_boxed"],
                "pred": "",
                "pred_boxed": None,
                "ok": False,
                "error": item["error"],
            }
            fout.write(json.dumps(rec, ensure_ascii=False) + "\n")
            n_fail += 1

        seen = n_fail
        for batch in iter_equal_length_batches(runnable, args.batch_size):
            try:
                preds = infer_batch(
                    model,
                    processor,
                    device,
                    [item["prompt"] for item in batch],
                    [item["pil"] for item in batch],
                    args.gen_length,
                    args.steps,
                    args.temperature,
                )
                errors = [None] * len(batch)
            except Exception as exc:
                preds = [""] * len(batch)
                errors = [repr(exc)] * len(batch)

            for item, pred, error in zip(batch, preds, errors):
                rec = {
                    "id": item["id"],
                    "image": item["image"],
                    "question": item["question"],
                    "gt": item["gt"],
                    "gt_boxed": item["gt_boxed"],
                    "pred": pred,
                    "pred_boxed": extract_boxed(pred) if not error else None,
                    "ok": error is None,
                    "batch_size": len(batch),
                    "fused_len": item["fused_len"],
                }
                if error is not None:
                    rec["error"] = error
                    n_fail += 1
                else:
                    n_ok += 1
                    if rec["pred_boxed"]:
                        n_boxed += 1
                        if rec["gt_boxed"] and rec["pred_boxed"].upper() == rec["gt_boxed"].upper():
                            n_match += 1
                fout.write(json.dumps(rec, ensure_ascii=False) + "\n")
                seen += 1
            fout.flush()
            elapsed = time.time() - t0
            print(
                f"[{seen}/{len(prepared)}] batch={len(batch)} fused_len={batch[0]['fused_len']} "
                f"ok={n_ok} fail={n_fail} boxed={n_boxed} match={n_match} {elapsed:.0f}s",
                flush=True,
            )

    print(
        f"Done. ok={n_ok} fail={n_fail} boxed={n_boxed} match={n_match}/{n_boxed or n_ok} "
        f"wrote {out_path}",
        flush=True,
    )


if __name__ == "__main__":
    main()
