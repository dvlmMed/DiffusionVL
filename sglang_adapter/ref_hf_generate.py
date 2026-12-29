"""Reference DiffusionVL inference through the HF path, for parity checks.

    python sglang_adapter/ref_hf_generate.py <model_path> <image> <question> [--gen_length N] [--steps N]

Mirrors infer_self_contained.py: the chat template's native image marker is
rewritten to the literal ``<image>`` so the processor emits ``IMAGE_TOKEN_INDEX``
(-200), which is what ``generate`` expects. Prints the generated token ids so an
SGLang run can be compared position by position.
"""
import argparse
import time

import torch
from PIL import Image
from transformers import AutoModelForCausalLM, AutoProcessor

QWEN_IMAGE_PLACEHOLDER = "<|vision_start|><|image_pad|><|vision_end|>"
OPENPANGU_IMAGE_PLACEHOLDER = "[unused18][unused19][unused20]"
LLAVA_IMAGE_PLACEHOLDER = "<image>"


def normalize_image_placeholder(text):
    return text.replace(QWEN_IMAGE_PLACEHOLDER, LLAVA_IMAGE_PLACEHOLDER).replace(
        OPENPANGU_IMAGE_PLACEHOLDER, LLAVA_IMAGE_PLACEHOLDER
    )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("model_path")
    ap.add_argument("image")
    ap.add_argument("question")
    ap.add_argument("--gen_length", type=int, default=128)
    ap.add_argument("--steps", type=int, default=32)
    ap.add_argument("--temperature", type=float, default=0.0)
    a = ap.parse_args()

    processor = AutoProcessor.from_pretrained(
        a.model_path, trust_remote_code=True, fix_mistral_regex=True
    )
    model = AutoModelForCausalLM.from_pretrained(
        a.model_path, trust_remote_code=True, torch_dtype=torch.bfloat16,
        low_cpu_mem_usage=True,
    ).eval().to("cuda:0")

    messages = [{"role": "user", "content": [{"type": "image"}, {"type": "text", "text": a.question}]}]
    text = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    text = normalize_image_placeholder(text)
    image = Image.open(a.image).convert("RGB")
    inputs = processor(text=[text], images=[image], return_tensors="pt", padding=True)
    n_ph = int((inputs["input_ids"] == -200).sum())
    if n_ph != 1:
        raise ValueError(f"expected one image placeholder, found {n_ph}")
    inputs = {k: v.to(model.device) if hasattr(v, "to") else v for k, v in inputs.items()}

    print(f"[prompt_len] {inputs['input_ids'].shape[1]}")
    print(f"[grid] {inputs['image_grid_thw'].tolist()}")

    torch.cuda.synchronize()
    t0 = time.time()
    with torch.inference_mode():
        out = model.generate(
            inputs=inputs["input_ids"],
            attention_mask=inputs.get("attention_mask"),
            images=inputs.get("pixel_values"),
            image_grid_thws=inputs.get("image_grid_thw"),
            modalities=["image"],
            gen_length=a.gen_length,
            steps=a.steps,
            temperature=a.temperature,
            remasking_strategy="low_confidence_static",
        )
    torch.cuda.synchronize()
    dt = time.time() - t0

    # generate_with_bd3lm already returns only the generated span.
    gen_ids = out[0].tolist()
    print(f"[out_shape] {tuple(out.shape)}")
    print(f"[mask_count] {gen_ids.count(151671)}")
    print(f"[gen_ids] {gen_ids}")
    print(f"[gen_text] {processor.decode(gen_ids, skip_special_tokens=True)!r}")
    print(f"[ref] {dt:.2f}s  {a.gen_length} tokens  {a.gen_length / max(dt, 1e-9):.1f} tok/s")


if __name__ == "__main__":
    main()
