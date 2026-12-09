import argparse
import json
import os
import shutil

from safetensors import safe_open
from safetensors.torch import save_file

# NOTE on scope:
# Weight-format conversion from the openPangu-VL checkpoint layout to the
# DiffusionVL checkpoint layout. openPangu-VL stores everything under
# `model.layers.*` / `model.embed_tokens` / `model.norm` / `lm_head` (text),
# and `visual.*` (vision tower incl. its two-branch merger, plus a separate
# `visual.vision_projection`).
#
# Output layout (the same one the HF Trainer writes, matching the Qwen3-VL
# converter, so a converted checkpoint and a fine-tuned checkpoint are
# interchangeable):
#
#   model-00001-of-00002.safetensors   language backbone (model.* / lm_head.*)
#   model-00002-of-00002.safetensors   model.vision_tower.vision_tower.*
#                                      model.mm_projector.merger.*  (fc1.*)
#   model.safetensors.index.json       maps every tensor to its shard
#   config.json                        nested text/vision config + mm_* fields
#   preprocessor_config.json           rewritten to the native Qwen2VL image
#                                      processor with openPangu's parameters
#                                      (patch 14 / merge 2 / CLIP norm), so no
#                                      remote-code processor is needed.
#
# `--emit-sidecars` additionally writes the split layout
# (vision_tower / projector safetensors + vision_config.json) used by the
# training-side loaders.

LM_SHARD = "model-00001-of-00002.safetensors"
VISUAL_SHARD = "model-00002-of-00002.safetensors"
INDEX_NAME = "model.safetensors.index.json"

VISION_MODULE_PREFIX = "model.vision_tower.vision_tower."
PROJECTOR_MODULE_PREFIX = "model.mm_projector.merger."

# openPangu-VL text config keys (flat in its config.json) that fold into the
# nested text_config of the DiffusionVL layout.
TEXT_CONFIG_KEYS = [
    "hidden_size", "num_hidden_layers", "num_attention_heads", "num_key_value_heads",
    "head_dim", "intermediate_size", "hidden_act", "rms_norm_eps", "bias",
    "vocab_size", "max_position_embeddings", "rope_theta", "rope_scaling",
    "max_window_layers", "use_sliding_window", "tie_word_embeddings",
    "attention_dropout", "initializer_range", "bos_token_id", "eos_token_id",
    "pad_token_id",
]

# Native Qwen2VL image processor parameters matching openPangu-VL's shipped
# processor (CLIP normalization, patch 14, temporal 2, merge 2).
NATIVE_PREPROCESSOR_CONFIG = {
    "image_processor_type": "Qwen2VLImageProcessor",
    "do_resize": True,
    "rescale_factor": 0.00392156862745098,
    "do_rescale": True,
    "do_normalize": True,
    "image_mean": [0.48145466, 0.4578275, 0.40821073],
    "image_std": [0.26862954, 0.26130258, 0.27577711],
    "min_pixels": 50176,
    "max_pixels": 3312400,
    "patch_size": 14,
    "temporal_patch_size": 2,
    "merge_size": 2,
}


def visual_stack_config(vision_config):
    """The mm_* fields `LlavaMetaModel.__init__` needs to build the visual stack."""
    return {
        "mm_projector_type": "openpangu_merger",
        # Projector input dim = the tower's fused output (out_hidden_size).
        "mm_hidden_size": vision_config.get("out_hidden_size"),
        "mm_vision_select_layer": -2,
        "mm_vision_select_feature": "patch",
        "mm_patch_merge_type": "flat",
        "use_mm_proj": True,
        "eager_vision_backbone": True,
    }


def _write_config(source_config_path, dest_path):
    with open(source_config_path) as fp:
        cfg = json.load(fp)

    text_config = {k: cfg[k] for k in TEXT_CONFIG_KEYS if k in cfg}
    out = {
        "model_type": "diffusionvl_openpanguvl",
        "architectures": ["DiffusionVLOpenPanguVLForCausalLM"],
        "mm_vision_tower": os.path.abspath(dest_path),
        "image_token_id": cfg.get("image_token_id", 46005),
        "video_token_id": cfg.get("video_token_id", 144208),
        "vision_start_token_id": cfg.get("vision_start_token_id", 45986),
        "vision_end_token_id": cfg.get("vision_end_token_id", 46007),
        "vision_config": cfg.get("vision_config"),
        "text_config": text_config,
        # bd3lm fields are training-time config; added by train.py / saved ckpts.
    }
    out.update(visual_stack_config(cfg.get("vision_config", {})))

    with open(os.path.join(dest_path, "config.json"), "w") as fp:
        json.dump(out, fp, indent=2, ensure_ascii=False)
        fp.write("\n")
    print("  - Writing config.json (model_type -> diffusionvl_openpanguvl, nested text_config, + mm_* fields)")


def convert_openpanguvl_to_diffusionvl(source_path, dest_path, emit_sidecars=False):
    dest_path = os.path.abspath(dest_path)
    os.makedirs(dest_path, exist_ok=True)

    # --- Copy non-weight files; rewrite processor config to the native class ---
    print("Copying configuration and tokenizer files...")
    weight_extensions = (".safetensors", ".bin", ".pth")
    tokenizer_files = {
        "tokenizer.model", "tokenizer_config.json", "special_tokens_map.json",
        "chat_template.json", "tokenization_openpangu.py", "generation_config.json",
    }
    source_config_path = None
    for filename in sorted(os.listdir(source_path)):
        if any(filename.endswith(ext) for ext in weight_extensions):
            continue
        if filename.endswith(".index.json"):
            continue
        src_file = os.path.join(source_path, filename)
        if not os.path.isfile(src_file):
            continue
        if filename == "config.json":
            source_config_path = src_file
        elif filename in ("preprocessor_config.json", "imageprocessor_openpangu_vl.py",
                          "processor_openpangu_vl.py", "videoprocessor_openpangu_vl.py",
                          "configuration_openpangu_vl.py", "modeling_openpangu_vl.py",
                          "modeling_openpangu_embedded.py", "video_preprocessor_config.json"):
            # Superseded: the training-side uses the vendored package under
            # llava/model/openpangu_remote and the native Qwen2VL processor.
            continue
        else:
            print(f"  - Copying {filename}")
            shutil.copy2(src_file, dest_path)

    if source_config_path is None:
        raise FileNotFoundError(f"No config.json found in {source_path}")
    _write_config(source_config_path, dest_path)

    with open(os.path.join(dest_path, "preprocessor_config.json"), "w") as fp:
        json.dump(NATIVE_PREPROCESSOR_CONFIG, fp, indent=2)
        fp.write("\n")
    print("  - Writing preprocessor_config.json (native Qwen2VLImageProcessor, openPangu params)")

    # --- Route tensors into buckets by key prefix ---
    # openPangu-VL tensor naming:
    #   model.layers.* / model.embed_tokens / model.norm -> language backbone
    #   lm_head.weight                                  -> language backbone
    #   visual.patch_embed/blocks/final_layernorm/merger -> vision tower (incl. merger)
    #   visual.vision_projection.fc1.*                  -> projector (fc1.*)
    print("\nRouting tensors from source safetensors into DiffusionVL buckets...")
    safetensors_files = sorted(
        f for f in os.listdir(source_path) if f.endswith(".safetensors")
    )
    if not safetensors_files:
        raise FileNotFoundError(f"No .safetensors weight files found in {source_path}")

    language = {}      # model.* / lm_head.*
    vision_tower = {}  # patch_embed.* / blocks.* / merger.* / final_layernorm.*
    projector = {}     # fc1.*

    TOWER_PREFIXES = ("visual.patch_embed.", "visual.blocks.", "visual.final_layernorm.", "visual.merger.")
    PROJ_PREFIX = "visual.vision_projection."

    for st_file in safetensors_files:
        st_path = os.path.join(source_path, st_file)
        print(f"  - Reading {st_file}")
        with safe_open(st_path, framework="pt") as f:
            for key in f.keys():
                tensor = f.get_tensor(key)
                if key.startswith("model.") or key.startswith("lm_head."):
                    language[key] = tensor
                elif any(key.startswith(p) for p in TOWER_PREFIXES):
                    vision_tower[key[len("visual."):]] = tensor
                elif key.startswith(PROJ_PREFIX):
                    projector[key[len(PROJ_PREFIX):]] = tensor
                else:
                    print(f"  WARNING: unclassified tensor (skipped): {key}")

    total = len(language) + len(vision_tower) + len(projector)
    print("\nRouting summary:")
    print(f"  language backbone : {len(language)} tensors")
    print(f"  vision tower      : {len(vision_tower)} tensors (incl. two-branch merger)")
    print(f"  projector         : {len(projector)} tensors (vision_projection fc1)")
    print(f"  total routed      : {total} tensors")

    # --- Write the merged, HF-loadable layout ---
    print("\nSaving merged checkpoint...")
    lm_shard_path = os.path.join(dest_path, LM_SHARD)
    save_file(language, lm_shard_path)
    print(f"  wrote {LM_SHARD} ({os.path.getsize(lm_shard_path) / 1e9:.2f} GB)")

    visual = {VISION_MODULE_PREFIX + k: v for k, v in vision_tower.items()}
    visual.update({PROJECTOR_MODULE_PREFIX + k: v for k, v in projector.items()})
    visual_shard_path = os.path.join(dest_path, VISUAL_SHARD)
    save_file(visual, visual_shard_path)
    print(f"  wrote {VISUAL_SHARD} ({os.path.getsize(visual_shard_path) / 1e9:.2f} GB)")

    weight_map = {k: LM_SHARD for k in language}
    weight_map.update({k: VISUAL_SHARD for k in visual})
    total_size = os.path.getsize(lm_shard_path) + os.path.getsize(visual_shard_path)
    with open(os.path.join(dest_path, INDEX_NAME), "w") as fp:
        json.dump({"metadata": {"total_size": total_size}, "weight_map": weight_map}, fp, indent=2)
        fp.write("\n")
    print(f"  wrote {INDEX_NAME} ({len(weight_map)} tensors, {total_size / 1e9:.2f} GB)")
    del visual

    leftover = os.path.join(dest_path, "model.safetensors")
    if os.path.isfile(leftover):
        raise FileExistsError(f"{leftover} would shadow {INDEX_NAME}; remove it before converting.")

    if emit_sidecars:
        print("\nSaving split-layout sidecars...")
        save_file(vision_tower, os.path.join(dest_path, "vision_tower.safetensors"))
        save_file(projector, os.path.join(dest_path, "projector.safetensors"))
        with open(os.path.join(source_config_path)) as fp:
            vision_cfg = json.load(fp).get("vision_config")
        if vision_cfg is not None:
            with open(os.path.join(dest_path, "vision_config.json"), "w") as fp:
                json.dump(vision_cfg, fp, indent=2)
                fp.write("\n")
        print("  wrote vision_tower / projector safetensors + vision_config.json")

    del language, vision_tower, projector

    print(f"\nConversion successful! DiffusionVL-openPanguVL checkpoint saved at: {dest_path}")
    print("Load it with DiffusionVLOpenPanguVLForCausalLM.from_pretrained(<dest_path>).")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Convert an openPangu-VL model to the DiffusionVL checkpoint format."
    )
    parser.add_argument("--source_path", type=str, required=True,
                        help="Path to the original openPangu-VL model directory.")
    parser.add_argument("--dest_path", type=str, required=True,
                        help="Path to save the converted DiffusionVL checkpoint.")
    parser.add_argument("--emit-sidecars", action="store_true",
                        help="Also write the legacy split layout (duplicates the visual weights).")
    args = parser.parse_args()
    convert_openpanguvl_to_diffusionvl(args.source_path, args.dest_path, args.emit_sidecars)
