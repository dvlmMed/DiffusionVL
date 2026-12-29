"""Verify fused-commit decoding is token-identical to the standalone commit.

Runs the same prompt twice with fuse_commit on and off and diffs the output.
"""
import sys
import torch
from PIL import Image
from transformers import AutoModelForCausalLM, AutoProcessor

MP = "/public/users/xuemaixuan/codes/DiffusionVL/exp/ckpts/tau"
IMG = "/public/users/rocket/Dataset/dvlm_distill_qwen38/SLAKE/imgs/xmlab1/source.jpg"
Q = ("What modality is used to take this image?\n"
     "You may provide brief reasoning. End your response with a concise final answer in \\boxed{}.")

model = AutoModelForCausalLM.from_pretrained(
    MP, trust_remote_code=True, torch_dtype=torch.bfloat16,
    device_map={"": 0}, low_cpu_mem_usage=True,
)
model.eval()
proc = AutoProcessor.from_pretrained(MP, trust_remote_code=True, fix_mistral_regex=True)
proc.image_processor.min_pixels = 147456
proc.image_processor.max_pixels = 1048576
img = Image.open(IMG).convert("RGB")
fmt = [{"role": "user", "content": [{"type": "text", "text": f"<image>\n{Q}"}]}]
text = proc.tokenizer.apply_chat_template(fmt, tokenize=False, add_generation_prompt=True)
inp = proc(text=[text], images=[img], return_tensors="pt", padding=True)
inp = {k: v.to("cuda:0") if hasattr(v, "to") else v for k, v in inp.items()}


def run(fuse):
    with torch.inference_mode():
        out = model.generate(
            inputs=inp["input_ids"], attention_mask=inp.get("attention_mask"),
            images=inp.get("pixel_values"), image_grid_thws=inp.get("image_grid_thw"),
            modalities=["image"], gen_length=128, steps=8, temperature=0.0,
            remasking_strategy="low_confidence_static", eos_token_id=model.config.eos_token_id,
            fuse_commit=fuse,
        )
    return out[0], int(getattr(model, "_nfe", -1))


a, na = run(False)
b, nb = run(True)
diff = (a != b).nonzero().flatten()
print("fuse off nfe:", na, "fuse on nfe:", nb)
print("differing positions:", diff.tolist()[:20], "count:", len(diff))
if len(diff):
    print("off:", proc.decode(a[diff[:5]], skip_special_tokens=False))
    print("on :", proc.decode(b[diff[:5]], skip_special_tokens=False))
