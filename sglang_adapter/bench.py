"""Benchmark DiffusionVL inference: HF reference vs a running SGLang server.

Both sides get the *same* raw prompt text and the same image, so the only
variable is the runtime.

    # HF (loads the checkpoint in-process)
    python sglang_adapter/bench.py hf --model <ckpt> --family qwen3vl \
        --image assets/benchmark.png --question "Describe this image." \
        --gen_length 64 --steps 8 --runs 3 --out /tmp/hf.json

    # SGLang (server already up)
    python sglang_adapter/bench.py sglang --port 31000 --family qwen3vl \
        --image assets/benchmark.png --question "Describe this image." \
        --max_new_tokens 64 --runs 3 --out /tmp/sg.json

    # compare token by token
    python sglang_adapter/bench.py compare /tmp/hf.json /tmp/sg.json

``--align_blocks`` pads the prompt with filler text until the model-side length
lands on a multiple of the dLLM block size. It matters because the HF canvas
starts its blocks at position 0 while SGLang starts each denoise block at the
prompt's end: the two grids only coincide on an aligned prompt.

``--ignore_eos`` keeps both runtimes generating past EOS so several blocks can be
compared instead of the first one ending the run.
"""
import argparse
import json
import statistics
import time
import urllib.request

BLOCK_SIZE = 8
PAD_TOKEN_TEXT = {"qwen3vl": "的", "openpangu": "，"}

# The single-image marker each family's processor understands.
FAMILY_VISION_MARKER = {
    "qwen3vl": "<|vision_start|><|image_pad|><|vision_end|>",
    "openpangu": "[unused18][unused19][unused20]",
}

FAMILY_TEMPLATES = {
    # Qwen3-VL chat template with one image.
    "qwen3vl": (
        "<|im_start|>user\n"
        "<|vision_start|><|image_pad|><|vision_end|>"
        "{q}{filler}<|im_end|>\n"
        "<|im_start|>assistant\n"
    ),
    # openPangu renders an image as [unused18][unused19][unused20] and wraps
    # turns with [unused9]/[unused10], not Qwen's <|im_start|> markers.
    "openpangu": (
        "<s>[unused9]系统：[unused10]"
        "[unused9]用户：[unused18][unused19][unused20]"
        "{q}{filler}[unused10]"
        "[unused9]助手："
    ),
}


FAMILY_TEMPLATES_TEXT = {
    "qwen3vl": "<|im_start|>user\n{q}{filler}<|im_end|>\n<|im_start|>assistant\n",
    "openpangu": "<s>[unused9]系统：[unused10][unused9]用户：{q}{filler}[unused10][unused9]助手：",
}


def build_prompt(family, question, filler=""):
    return FAMILY_TEMPLATES[family].format(q=question, filler=filler)


def n_visual_tokens(processor, image, family):
    out = processor(
        text=[FAMILY_VISION_MARKER[family]], images=[image], return_tensors="pt"
    )
    g = out["image_grid_thw"][0].tolist()
    merge = getattr(processor.image_processor, "merge_size", 2)
    return g[0] * g[1] * g[2] // (merge * merge)


def align_filler(processor, family, question, n_vis, block_size=BLOCK_SIZE,
                 has_image=True, text_only=False):
    """Return the filler text that puts the model-side prompt on the block grid."""
    tok = getattr(processor, "tokenizer", processor)
    for k in range(block_size):
        filler = PAD_TOKEN_TEXT[family] * k
        if text_only:
            text = FAMILY_TEMPLATES_TEXT[family].format(q=question, filler=filler)
        else:
            text = build_prompt(family, question, filler)
        ids = tok(text)["input_ids"]
        model_len = len(ids) - 1 + n_vis if has_image else len(ids)
        if model_len % block_size == 0:
            return filler, model_len, k
    raise RuntimeError("could not align the prompt to the block grid")


def run_hf(a):
    import torch
    from PIL import Image
    from transformers import AutoModelForCausalLM, AutoProcessor

    processor = AutoProcessor.from_pretrained(
        a.model, trust_remote_code=True, fix_mistral_regex=True
    )
    image = Image.open(a.image).convert("RGB")

    filler = ""
    if a.align_blocks:
        n_vis = 0 if a.text_only else n_visual_tokens(processor, image, a.family)
        filler, model_len, k = align_filler(
            processor, a.family, a.question, n_vis,
            has_image=not a.text_only, text_only=a.text_only)
        print(f"[align] n_vis={n_vis} filler_tokens={k} model_prompt_len={model_len}")

    raw_prompt = build_prompt(a.family, a.question, filler)
    if a.text_only:
        raw_prompt = FAMILY_TEMPLATES_TEXT[a.family].format(
            q=a.question, filler=filler
        )
    model = (
        AutoModelForCausalLM.from_pretrained(
            a.model, trust_remote_code=True, torch_dtype=torch.bfloat16,
            low_cpu_mem_usage=True,
        )
        .eval()
        .to("cuda:0")
    )
    if a.text_only:
        inputs = processor(text=[raw_prompt], return_tensors="pt")
    else:
        inputs = processor(text=[raw_prompt], images=[image], return_tensors="pt")
    inputs = {k2: v.to(model.device) if hasattr(v, "to") else v for k2, v in inputs.items()}

    def once():
        torch.cuda.synchronize()
        t0 = time.time()
        kwargs = {}
        if a.ignore_eos:
            # The BD3-LM loop breaks on this id; -1 never matches.
            kwargs["eos_token_id"] = -1
        with torch.inference_mode():
            out = model.generate(
                inputs=inputs["input_ids"],
                images=inputs.get("pixel_values"),
                image_grid_thws=inputs.get("image_grid_thw"),
                gen_length=a.gen_length,
                steps=a.steps,
                temperature=0.0,
                remasking_strategy="low_confidence_static",
                **kwargs,
            )
        torch.cuda.synchronize()
        return time.time() - t0, out[0].tolist()

    for _ in range(a.warmup):
        once()
    runs = [once() for _ in range(a.runs)]
    times = [r[0] for r in runs]
    ids = runs[-1][1]
    return {
        "path": "hf",
        "prompt_tokens": int(inputs["input_ids"].shape[1]),
        "filler_tokens": len(filler),
        "gen_ids": ids,
        "seconds": times,
        "seconds_median": statistics.median(times),
        "gen_tokens": len(ids),
        "tokens_per_s": len(ids) / statistics.median(times),
    }


def run_sglang(a):
    filler = ""
    if a.align_blocks:
        from PIL import Image
        from transformers import AutoProcessor

        processor = AutoProcessor.from_pretrained(a.model, trust_remote_code=True)
        image = Image.open(a.image).convert("RGB")
        n_vis = 0 if a.text_only else n_visual_tokens(processor, image, a.family)
        filler, model_len, k = align_filler(
            processor, a.family, a.question, n_vis,
            has_image=not a.text_only, text_only=a.text_only)
        print(f"[align] n_vis={n_vis} filler_tokens={k} model_prompt_len={model_len}")

    raw_prompt = build_prompt(a.family, a.question, filler)
    if a.text_only:
        raw_prompt = FAMILY_TEMPLATES_TEXT[a.family].format(
            q=a.question, filler=filler
        )
    payload = {
        "text": raw_prompt,
        "sampling_params": {
            "max_new_tokens": a.max_new_tokens,
            "temperature": 0,
            "ignore_eos": bool(a.ignore_eos),
        },
    }
    if not a.text_only:
        payload["image_data"] = a.image
    body = json.dumps(payload).encode()

    def once():
        req = urllib.request.Request(
            f"http://127.0.0.1:{a.port}/generate",
            data=body,
            headers={"Content-Type": "application/json"},
        )
        t0 = time.time()
        with urllib.request.urlopen(req, timeout=3600) as resp:
            out = json.loads(resp.read())
        return time.time() - t0, out["output_ids"], out.get("meta_info", {})

    for _ in range(a.warmup):
        once()
    runs = [once() for _ in range(a.runs)]
    times = [r[0] for r in runs]
    ids = runs[-1][1]
    meta = runs[-1][2]
    return {
        "path": "sglang",
        "prompt_tokens": meta.get("prompt_tokens"),
        "filler_tokens": len(filler),
        "gen_ids": ids,
        "seconds": times,
        "seconds_median": statistics.median(times),
        "gen_tokens": len(ids),
        "tokens_per_s": len(ids) / statistics.median(times),
    }


def compare(a_path, b_path):
    with open(a_path) as f:
        a = json.load(f)
    with open(b_path) as f:
        b = json.load(f)
    ia, ib = a["gen_ids"], b["gen_ids"]
    n = 0
    for x, y in zip(ia, ib):
        if x != y:
            break
        n += 1
    print(json.dumps({
        "hf_prompt_tokens": a["prompt_tokens"],
        "sglang_prompt_tokens": b["prompt_tokens"],
        "hf_gen_tokens": len(ia),
        "sglang_gen_tokens": len(ib),
        "common_prefix": n,
        "exact_match": ia == ib,
        "prefix_match_ratio": n / max(len(ia), len(ib), 1),
        "first_divergence": None if ia == ib else n,
        "hf_at_divergence": ia[n:][:8],
        "sglang_at_divergence": ib[n:][:8],
        "hf_seconds_median": a["seconds_median"],
        "sglang_seconds_median": b["seconds_median"],
        "hf_tokens_per_s": a["tokens_per_s"],
        "sglang_tokens_per_s": b["tokens_per_s"],
        "speedup_vs_hf": a["seconds_median"] / b["seconds_median"],
    }, indent=2))


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)

    for name in ("hf", "sglang"):
        p = sub.add_parser(name)
        p.add_argument("--family", choices=sorted(FAMILY_TEMPLATES), required=True)
        p.add_argument("--image", required=True)
        p.add_argument("--question", required=True)
        p.add_argument("--runs", type=int, default=3)
        p.add_argument("--warmup", type=int, default=1)
        p.add_argument("--out")
        p.add_argument("--align_blocks", action="store_true")
        p.add_argument("--ignore_eos", action="store_true")
        p.add_argument("--text_only", action="store_true")
        if name == "hf":
            p.add_argument("--model", required=True)
            p.add_argument("--gen_length", type=int, default=64)
            p.add_argument("--steps", type=int, default=8)
        else:
            p.add_argument("--port", type=int, default=31000)
            p.add_argument("--max_new_tokens", type=int, default=64)
            p.add_argument("--model", default=None,
                           help="checkpoint path, needed only with --align_blocks")

    p = sub.add_parser("compare")
    p.add_argument("a")
    p.add_argument("b")

    a = ap.parse_args()
    if a.cmd == "compare":
        compare(a.a, a.b)
        return

    if a.cmd == "sglang" and a.align_blocks and not a.model:
        ap.error("--align_blocks needs --model on the sglang side")

    result = run_hf(a) if a.cmd == "hf" else run_sglang(a)
    result["family"] = a.family
    result["image"] = a.image
    result["question"] = a.question
    result["aligned"] = bool(a.align_blocks)
    print(json.dumps({k: v for k, v in result.items() if k != "gen_ids"}, indent=2))
    print(f"[gen_ids] {result['gen_ids'][:40]}")
    if a.out:
        with open(a.out, "w") as f:
            json.dump(result, f)
        print(f"[saved] {a.out}")


if __name__ == "__main__":
    main()
