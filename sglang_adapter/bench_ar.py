"""AR (autoregressive) baseline for a DiffusionVL checkpoint.

The papers compare block diffusion against *autoregressive* decoding: one
forward per token with a KV cache. The checkpoint's own `generate` is BD3 block
diffusion, so this script drives a plain causal loop by hand:

  prefill (wrapper forward, images merged, use_cache=True)
  -> for each new token: embed -> inner model step with past_key_values
  -> lm_head -> argmax -> next token

    CUDA_VISIBLE_DEVICES=1 python sglang_adapter/bench_ar.py \
        --model <ckpt> --image /tmp/hello.png \
        --question "What text is in this image?" --gen_length 32 --runs 3 --warmup 1
"""
import argparse
import json
import statistics
import time

import torch
from PIL import Image
from transformers import AutoModelForCausalLM, AutoProcessor

TEMPLATES = {
    "qwen3vl": (
        "<|im_start|>user\n<|vision_start|><|image_pad|><|vision_end|>"
        "{q}{filler}<|im_end|>\n<|im_start|>assistant\n"
    ),
    "openpangu": (
        "<s>[unused9]系统：[unused10][unused9]用户：[unused18][unused19][unused20]"
        "{q}{filler}[unused10][unused9]助手："
    ),
}

QUESTION = "What text is in this image?"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--family", default="qwen3vl", choices=sorted(TEMPLATES))
    ap.add_argument("--image", required=True)
    ap.add_argument("--question", default=QUESTION)
    ap.add_argument("--filler", default="")
    ap.add_argument("--gen_length", type=int, default=32)
    ap.add_argument("--runs", type=int, default=1)
    ap.add_argument("--warmup", type=int, default=0)
    ap.add_argument("--out")
    a = ap.parse_args()

    processor = AutoProcessor.from_pretrained(
        a.model, trust_remote_code=True, fix_mistral_regex=True
    )
    image = Image.open(a.image).convert("RGB")
    text = TEMPLATES[a.family].format(q=a.question, filler=a.filler)
    inputs = processor(text=[text], images=[image], return_tensors="pt")

    model = (
        AutoModelForCausalLM.from_pretrained(
            a.model, trust_remote_code=True, torch_dtype=torch.bfloat16,
            low_cpu_mem_usage=True,
        )
        .eval()
        .to("cuda:0")
    )
    inputs = {
        k: v.to(model.device) if hasattr(v, "to") else v for k, v in inputs.items()
    }
    embed = model.get_input_embeddings()
    lm_head = model.lm_head

    def ar_decode(prompt_ids, pixel_values, grid_thw, n_new):
        # Prefill through the wrapper so the image features are merged exactly
        # like the BD3 path does.
        prompt_ids = prompt_ids[:, : n_new * 0] if n_new == 0 else prompt_ids
        out = model(
            input_ids=prompt_ids,
            images=pixel_values,
            image_grid_thws=grid_thw,
            use_cache=True,
        )
        past = out.past_key_values
        next_id = out.logits[:, -1].float().argmax(dim=-1, keepdim=True)
        gen = [next_id]
        for _ in range(n_new - 1):
            emb = embed(next_id)
            step = model.model(
                inputs_embeds=emb,
                past_key_values=past,
                use_cache=True,
            )
            past = step.past_key_values if hasattr(step, "past_key_values") else past
            hidden = step.last_hidden_state if hasattr(step, "last_hidden_state") else step[0]
            next_id = lm_head(hidden[:, -1]).float().argmax(dim=-1, keepdim=True)
            gen.append(next_id)
        return torch.cat([prompt_ids] + gen, dim=1)[0].tolist()

    prompt_ids = inputs["input_ids"]
    prompt_len = int(prompt_ids.shape[1])

    def once():
        torch.cuda.synchronize()
        t0 = time.time()
        with torch.inference_mode():
            ids = ar_decode(
                prompt_ids,
                inputs.get("pixel_values"),
                inputs.get("image_grid_thw"),
                a.gen_length,
            )
        torch.cuda.synchronize()
        return time.time() - t0, ids

    for _ in range(a.warmup):
        once()
    runs = [once() for _ in range(a.runs)]
    times = [r[0] for r in runs]
    ids = runs[-1][1]
    gen_ids = ids[prompt_len:]
    res = {
        "path": "hf_ar",
        "prompt_tokens": prompt_len,
        "gen_ids": gen_ids,
        "seconds": times,
        "seconds_median": statistics.median(times),
        "gen_tokens": len(gen_ids),
        "tokens_per_s": len(gen_ids) / statistics.median(times),
    }
    print(json.dumps(res, ensure_ascii=False))
    if a.out:
        with open(a.out, "w") as f:
            json.dump(res, f)


if __name__ == "__main__":
    main()
