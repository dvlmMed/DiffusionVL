"""Sanity check against the checkpoint that scored 100% boxed in prior evals."""
import sys, torch
from PIL import Image
from transformers import AutoModelForCausalLM, AutoProcessor

MP = sys.argv[1] if len(sys.argv) > 1 else (
    "/public/users/xuemaixuan/data/dvlm/outputs/diffusionvl_qwen3vl_grpo336_distill_633k/"
    "grpo336_distill_qwen38_633k_sft_5ep/checkpoint-39590"
)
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
print("placeholders:", int((inp["input_ids"] == -200).sum()))
inp = {k: v.to("cuda:0") if hasattr(v, "to") else v for k, v in inp.items()}

for steps in (8, 4, 2):
    with torch.inference_mode():
        out = model.generate(
            inputs=inp["input_ids"], attention_mask=inp.get("attention_mask"),
            images=inp.get("pixel_values"), image_grid_thws=inp.get("image_grid_thw"),
            modalities=["image"], gen_length=512, steps=steps, temperature=0.0,
            top_p=1.0, remasking_strategy="low_confidence_static",
            eos_token_id=model.config.eos_token_id,
        )
    txt = proc.decode(out[0], skip_special_tokens=True).strip()
    eos = int((out[0] == model.config.eos_token_id).sum())
    print(f"steps={steps} eos={eos} TEXT: {txt[:300]!r}")
