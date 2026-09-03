"""Measure whether image changes propagate through DiffusionVL inference.

For each row, keeps the prompt fixed and compares `original_image` with the
row's shuffled `image`. Both images are resized to the same square resolution
so tensors can be compared elementwise at every stage.
"""

import argparse
import importlib
import json
from pathlib import Path

import torch
import torch.nn.functional as F
from PIL import Image
from transformers import AutoModelForCausalLM, AutoProcessor


def tensor_metrics(a: torch.Tensor, b: torch.Tensor):
    a = a.detach().float().reshape(-1)
    b = b.detach().float().reshape(-1)
    if a.numel() == 0 and b.numel() == 0:
        return {
            "numel": 0,
            "cosine": None,
            "relative_l2": None,
            "max_abs_diff": None,
            "mean_abs_diff": None,
            "exactly_equal": True,
        }
    diff = a - b
    return {
        "numel": a.numel(),
        "cosine": F.cosine_similarity(a, b, dim=0).item(),
        "relative_l2": (diff.norm() / a.norm().clamp_min(1e-12)).item(),
        "max_abs_diff": diff.abs().max().item(),
        "mean_abs_diff": diff.abs().mean().item(),
        "exactly_equal": bool(torch.equal(a, b)),
    }


def build_inputs(processor, image_path, question, resize, fix_image_placeholder):
    image = Image.open(image_path).convert("RGB")
    if resize:
        image = image.resize((resize, resize), Image.Resampling.BICUBIC)
    messages = [
        {"role": "user", "content": [{"type": "image"}, {"type": "text", "text": question}]},
    ]
    text = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    if fix_image_placeholder:
        text = text.replace(
            "<|vision_start|><|image_pad|><|vision_end|>", "<image>"
        )
    return processor(text=[text], images=[image], return_tensors="pt", padding=True)


@torch.inference_mode()
def trace_one(
    model, processor, prepare_multimodal, image_path, question, resize,
    fix_image_placeholder,
):
    device = next(model.parameters()).device
    inputs = build_inputs(
        processor, image_path, question, resize, fix_image_placeholder
    )
    inputs = {k: v.to(device) if hasattr(v, "to") else v for k, v in inputs.items()}
    grid_tensor = inputs["image_grid_thw"]
    grid_list = [tuple(x.tolist()) for x in grid_tensor]
    pixels = inputs["pixel_values"].to(dtype=torch.bfloat16)

    vision_main, vision_deepstack = model.model.encode_images(
        pixels, image_grid_thw=grid_tensor
    )
    projected_main, projected_deepstack = model.model.mm_projector(
        (vision_main, vision_deepstack)
    )

    (
        _,
        _,
        _,
        _,
        inputs_embeds,
        _,
        visual_pos_masks,
        deepstack_visual_embeds,
    ) = prepare_multimodal(
        model.model,
        inputs["input_ids"],
        None,
        inputs.get("attention_mask"),
        None,
        None,
        pixels,
        modalities=["image"],
        image_grid_thws=grid_list,
    )

    first_block_logits = {}

    def capture_first_block(_module, _args, output):
        if not first_block_logits and output.ndim == 3 and output.shape[1] == model.block_size:
            first_block_logits["value"] = output.detach().float().cpu()

    hook = model.lm_head.register_forward_hook(capture_first_block)
    try:
        output_ids = model.generate_with_bd3lm(
            inputs_embeds=inputs_embeds,
            visual_pos_masks=visual_pos_masks,
            deepstack_visual_embeds=deepstack_visual_embeds,
            gen_length=model.block_size,
            steps=model.block_size,
            temperature=0.0,
            remasking_strategy="low_confidence_static",
        )
    finally:
        hook.remove()

    visual_embeds = (
        inputs_embeds[visual_pos_masks]
        if visual_pos_masks is not None
        else inputs_embeds.new_empty((0, inputs_embeds.shape[-1]))
    )
    return {
        "pixel_values": pixels.detach().cpu(),
        "vision_main": vision_main.detach().cpu(),
        "vision_deepstack": [x.detach().cpu() for x in vision_deepstack],
        "projector_main": projected_main.detach().cpu(),
        "projector_deepstack": [x.detach().cpu() for x in projected_deepstack],
        "inputs_embeds": inputs_embeds.detach().cpu(),
        "visual_inputs_embeds": visual_embeds.detach().cpu(),
        "first_block_logits": first_block_logits["value"],
        "first_block_argmax": first_block_logits["value"].argmax(dim=-1),
        "output_ids": output_ids.detach().cpu(),
        "grid_thw": grid_list,
        "image_token_count": int((inputs["input_ids"] == -200).sum().item()),
        "visual_mask_present": visual_pos_masks is not None,
        "visual_token_count": (
            int(visual_pos_masks.sum().item())
            if visual_pos_masks is not None
            else 0
        ),
    }


def compare_traces(a, b):
    result = {
        "pixel_values": tensor_metrics(a["pixel_values"], b["pixel_values"]),
        "vision_main": tensor_metrics(a["vision_main"], b["vision_main"]),
        "projector_main": tensor_metrics(a["projector_main"], b["projector_main"]),
        "multimodal_inputs_embeds": tensor_metrics(a["inputs_embeds"], b["inputs_embeds"]),
        "visual_inputs_embeds": tensor_metrics(
            a["visual_inputs_embeds"], b["visual_inputs_embeds"]
        ),
        "first_block_logits": tensor_metrics(
            a["first_block_logits"], b["first_block_logits"]
        ),
    }
    for name in ("vision_deepstack", "projector_deepstack"):
        result[name] = [
            tensor_metrics(x, y) for x, y in zip(a[name], b[name])
        ]
    argmax_a = a["first_block_argmax"]
    argmax_b = b["first_block_argmax"]
    result["first_block_argmax"] = {
        "changed": int((argmax_a != argmax_b).sum().item()),
        "total": argmax_a.numel(),
        "change_rate": float((argmax_a != argmax_b).float().mean().item()),
        "original": argmax_a.tolist(),
        "shuffled": argmax_b.tolist(),
    }
    result["generated_block"] = {
        "identical": bool(torch.equal(a["output_ids"], b["output_ids"])),
        "original": a["output_ids"].tolist(),
        "shuffled": b["output_ids"].tolist(),
    }
    return result


def summarize(records):
    stages = [
        "pixel_values",
        "vision_main",
        "projector_main",
        "visual_inputs_embeds",
        "multimodal_inputs_embeds",
        "first_block_logits",
    ]
    summary = {"n": len(records), "stages": {}}
    for stage in stages:
        cosine = [
            r["metrics"][stage]["cosine"] for r in records
            if r["metrics"][stage]["cosine"] is not None
        ]
        relative_l2 = [
            r["metrics"][stage]["relative_l2"] for r in records
            if r["metrics"][stage]["relative_l2"] is not None
        ]
        summary["stages"][stage] = {
            "mean_cosine": sum(cosine) / len(cosine) if cosine else None,
            "mean_relative_l2": (
                sum(relative_l2) / len(relative_l2) if relative_l2 else None
            ),
            "all_exactly_equal": all(r["metrics"][stage]["exactly_equal"] for r in records),
        }
    summary["first_block_argmax_changed"] = sum(
        r["metrics"]["first_block_argmax"]["changed"] for r in records
    )
    summary["first_block_argmax_total"] = sum(
        r["metrics"]["first_block_argmax"]["total"] for r in records
    )
    summary["generated_blocks_identical"] = sum(
        r["metrics"]["generated_block"]["identical"] for r in records
    )
    return summary


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model_path", required=True)
    parser.add_argument("--pair_data", nargs="+", required=True)
    parser.add_argument("--num_pairs_per_file", type=int, default=3)
    parser.add_argument("--resize", type=int, default=512)
    parser.add_argument(
        "--fix_image_placeholder",
        action="store_true",
        help="Replace Qwen <|image_pad|> triplet with DiffusionVL <image>.",
    )
    parser.add_argument("--output_path", required=True)
    args = parser.parse_args()

    model = AutoModelForCausalLM.from_pretrained(
        args.model_path,
        trust_remote_code=True,
        torch_dtype=torch.bfloat16,
        device_map="cuda:0" if torch.cuda.is_available() else None,
        low_cpu_mem_usage=True,
    )
    model.eval()
    processor = AutoProcessor.from_pretrained(
        args.model_path, trust_remote_code=True, fix_mistral_regex=True
    )
    remote_module = importlib.import_module(model.__class__.__module__)
    prepare_multimodal = remote_module.prepare_inputs_labels_for_multimodal

    all_records = []
    summaries = {}
    for data_path in args.pair_data:
        rows = json.loads(Path(data_path).read_text())[: args.num_pairs_per_file]
        dataset = "slake" if "slake" in Path(data_path).name.lower() else "omnimed"
        records = []
        for index, row in enumerate(rows, 1):
            question = row["conversations"][0]["value"].replace("<image>", "").strip()
            original = trace_one(
                model, processor, prepare_multimodal,
                row["original_image"], question, args.resize,
                args.fix_image_placeholder,
            )
            shuffled = trace_one(
                model, processor, prepare_multimodal,
                row["image"], question, args.resize,
                args.fix_image_placeholder,
            )
            record = {
                "dataset": dataset,
                "index": index,
                "id": row["id"],
                "question": question,
                "original_image": row["original_image"],
                "shuffled_image": row["image"],
                "grid_thw": original["grid_thw"],
                "image_token_count": original["image_token_count"],
                "visual_mask_present": original["visual_mask_present"],
                "visual_token_count": original["visual_token_count"],
                "metrics": compare_traces(original, shuffled),
            }
            records.append(record)
            all_records.append(record)
            print(
                f"{dataset} {index}/{len(rows)} "
                f"vision_rel_l2={record['metrics']['vision_main']['relative_l2']:.6f} "
                f"projector_rel_l2={record['metrics']['projector_main']['relative_l2']:.6f} "
                f"logits_rel_l2={record['metrics']['first_block_logits']['relative_l2']:.6f} "
                f"argmax_changed={record['metrics']['first_block_argmax']['changed']}",
                flush=True,
            )
        summaries[dataset] = summarize(records)

    output = {
        "model_path": args.model_path,
        "resize": args.resize,
        "pairs_per_dataset": args.num_pairs_per_file,
        "fix_image_placeholder": args.fix_image_placeholder,
        "summary": summaries,
        "records": all_records,
    }
    Path(args.output_path).write_text(
        json.dumps(output, ensure_ascii=False, indent=2) + "\n"
    )
    print(json.dumps(summaries, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
