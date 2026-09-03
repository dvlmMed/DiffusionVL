import argparse
import json
import os
import shutil

from safetensors import safe_open
from safetensors.torch import save_file
from huggingface_hub import snapshot_download

# NOTE on scope:
# This script only performs a *weight-format* conversion from the upstream
# Qwen3-VL layout to the DiffusionVL checkpoint layout. Qwen3-VL introduces
# several visual-encoder changes over Qwen2.5-VL:
#   - DeepStack multi-layer feature fusion (deepstack_merger_list)
#   - a learned positional embedding (pos_embed)
#   - interleaved MRope (mrope_interleaved)
#   - QK-norm in the language-model attention (self_attn.q/k_norm)
# These weights are preserved faithfully, but actually loading and running
# them inside DiffusionVL additionally requires a `transformers` release that
# ships `Qwen3VLForConditionalGeneration`.
#
# Output layout (the same one the HF Trainer writes, so a converted checkpoint
# and a fine-tuned checkpoint are interchangeable):
#
#   model-00001-of-00002.safetensors   language backbone (model.* / lm_head.*)
#   model-00002-of-00002.safetensors   model.vision_tower.vision_tower.*
#                                      model.mm_projector.merger.*
#   model.safetensors.index.json       maps every tensor to its shard
#   config.json                        + mm_* fields describing the visual stack
#
# `--emit-sidecars` additionally writes the older split layout
# (vision_tower / projector / deepstack_merger safetensors + vision_config.json)
# for tooling that still expects it. It is off by default because keeping both
# copies means the visual weights are stored twice and the loader has to guess
# which one is authoritative.

LM_SHARD = "model-00001-of-00002.safetensors"
VISUAL_SHARD = "model-00002-of-00002.safetensors"
INDEX_NAME = "model.safetensors.index.json"

VISION_MODULE_PREFIX = "model.vision_tower.vision_tower."
PROJECTOR_MODULE_PREFIX = "model.mm_projector.merger."


def _resolve_source(source_path):
    if os.path.isdir(source_path):
        print(f"Source path '{source_path}' is a local directory. Using it directly.")
        return source_path

    print(
        f"Source path '{source_path}' not found locally. Assuming it's a Hugging Face "
        f"Hub repo id and attempting to download."
    )
    local_path = snapshot_download(source_path)
    print(f"Model successfully downloaded to: {local_path}")
    return local_path


def visual_stack_config(vision_config, projector_type="qwen3_merger"):
    """The mm_* fields `LlavaMetaModel.__init__` needs to build the visual stack.

    Without these the visual submodules are created only after the state dict
    has been applied, so their weights are dropped as UNEXPECTED and silently
    re-read from elsewhere. `mm_vision_tower` is rebound to the checkpoint's own
    directory at load time; the value stored here is only a sane default.
    """
    return {
        "mm_projector_type": projector_type,
        "mm_hidden_size": vision_config.get("hidden_size"),
        "mm_vision_select_layer": -2,
        "mm_vision_select_feature": "patch",
        "mm_patch_merge_type": "flat",
        "use_mm_proj": True,
        "eager_vision_backbone": True,
    }


def _write_config(source_config_path, dest_path, emit_sidecars):
    with open(source_config_path, "r") as fp:
        cfg = json.load(fp)

    # Select the DiffusionVL config / model classes at load time.
    cfg["model_type"] = "diffusionvl_qwen3vl"
    cfg["architectures"] = ["DiffusionVLQwen3VLForCausalLM"]
    cfg["mm_vision_tower"] = dest_path
    cfg.update(visual_stack_config(cfg.get("vision_config", {})))

    with open(os.path.join(dest_path, "config.json"), "w") as fp:
        json.dump(cfg, fp, indent=2, ensure_ascii=False)
        fp.write("\n")
    print("  - Writing config.json (model_type -> diffusionvl_qwen3vl, + mm_* fields)")

    if emit_sidecars and cfg.get("vision_config") is not None:
        with open(os.path.join(dest_path, "vision_config.json"), "w") as fp:
            json.dump(cfg["vision_config"], fp, indent=2)
            fp.write("\n")
        print("  - Writing vision_config.json (split-layout sidecar)")


def convert_qwen3vl_to_diffusionvl(source_path, dest_path, emit_sidecars=False):
    """Remap an upstream Qwen3-VL checkpoint into the DiffusionVL layout.

    Unlike the Qwen2.5-VL converter we avoid instantiating
    `Qwen3VLForConditionalGeneration` (memory-heavy, and absent from older
    `transformers` releases). Reading the safetensors directly is sufficient
    because the upstream key naming is already regular.
    """
    source_local_path = _resolve_source(source_path)
    dest_path = os.path.abspath(dest_path)
    os.makedirs(dest_path, exist_ok=True)

    # --- Copy all non-weight configuration / tokenizer files first ---
    print("Copying all configuration and tokenizer files...")
    files_to_ignore = [".git", ".gitattributes"]
    weight_extensions = [".safetensors", ".bin", ".pth"]
    source_config_path = None
    for filename in sorted(os.listdir(source_local_path)):
        if filename in files_to_ignore:
            continue
        # Skip weight files and any sharded index; we write our own.
        if any(filename.endswith(ext) for ext in weight_extensions):
            continue
        if filename.endswith(".index.json"):
            continue

        src_file = os.path.join(source_local_path, filename)
        if not os.path.isfile(src_file):
            continue
        if filename == "config.json":
            source_config_path = src_file
        else:
            print(f"  - Copying {filename}")
            shutil.copy2(src_file, dest_path)

    if source_config_path is None:
        raise FileNotFoundError(f"No config.json found in {source_local_path}")
    _write_config(source_config_path, dest_path, emit_sidecars)

    # --- Route tensors into buckets by key prefix ---
    # Upstream Qwen3-VL tensor naming (all under a top-level `model.`):
    #   model.language_model.*                       -> language backbone
    #   model.visual.merger.*                        -> main patch merger (projector)
    #   model.visual.deepstack_merger_list.{0,1,2}.* -> DeepStack mergers
    #   model.visual.* (the rest)                    -> vision tower backbone
    print("\nRouting tensors from source safetensors into DiffusionVL buckets...")
    safetensors_files = sorted(
        f for f in os.listdir(source_local_path) if f.endswith(".safetensors")
    )
    if not safetensors_files:
        raise FileNotFoundError(
            f"No .safetensors weight files found in {source_local_path}"
        )

    language = {}      # model.* / lm_head.*
    vision_tower = {}  # blocks.*, patch_embed.*, pos_embed.*
    projector = {}     # linear_fc*.*, norm.*
    deepstack = {}     # deepstack_merger_list.*

    LM_PREFIX = "model.language_model."
    MERGER_PREFIX = "model.visual.merger."
    DEEPSTACK_PREFIX = "model.visual.deepstack_merger_list."
    VISUAL_PREFIX = "model.visual."

    for st_file in safetensors_files:
        st_path = os.path.join(source_local_path, st_file)
        print(f"  - Reading {st_file}")
        with safe_open(st_path, framework="pt") as f:
            for key in f.keys():
                tensor = f.get_tensor(key)
                if key.startswith(LM_PREFIX):
                    language["model." + key[len(LM_PREFIX):]] = tensor
                elif key.startswith(MERGER_PREFIX):
                    projector[key[len(MERGER_PREFIX):]] = tensor
                elif key.startswith(DEEPSTACK_PREFIX):
                    # Keep the deepstack_merger_list.N. structure.
                    deepstack[key[len(VISUAL_PREFIX):]] = tensor
                elif key.startswith(VISUAL_PREFIX):
                    vision_tower[key[len(VISUAL_PREFIX):]] = tensor
                elif key.startswith("lm_head."):
                    # Untied output head (present when tie_word_embeddings=False).
                    language[key] = tensor
                else:
                    # Unrecognized key; surface it rather than silently dropping.
                    print(f"  WARNING: unclassified tensor (skipped): {key}")

    total = len(language) + len(vision_tower) + len(projector) + len(deepstack)
    print("\nRouting summary:")
    print(f"  language backbone : {len(language)} tensors")
    print(f"  visual backbone   : {len(vision_tower)} tensors")
    print(f"  main merger       : {len(projector)} tensors")
    print(f"  DeepStack mergers : {len(deepstack)} tensors")
    print(f"  total routed      : {total} tensors")

    # --- Write the merged, HF-loadable layout ---
    print("\nSaving merged checkpoint...")
    lm_shard_path = os.path.join(dest_path, LM_SHARD)
    save_file(language, lm_shard_path)
    print(f"  wrote {LM_SHARD} ({os.path.getsize(lm_shard_path) / 1e9:.2f} GB)")

    visual = {VISION_MODULE_PREFIX + k: v for k, v in vision_tower.items()}
    visual.update({VISION_MODULE_PREFIX + k: v for k, v in deepstack.items()})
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

    # A leftover unsharded model.safetensors would shadow the index.
    leftover = os.path.join(dest_path, "model.safetensors")
    if os.path.isfile(leftover):
        raise FileExistsError(
            f"{leftover} would shadow {INDEX_NAME}; remove it before converting."
        )

    if emit_sidecars:
        print("\nSaving split-layout sidecars...")
        save_file(vision_tower, os.path.join(dest_path, "vision_tower.safetensors"))
        save_file(projector, os.path.join(dest_path, "projector.safetensors"))
        if deepstack:
            save_file(deepstack, os.path.join(dest_path, "deepstack_merger.safetensors"))
        print("  wrote vision_tower / projector / deepstack_merger safetensors")

    del language, vision_tower, projector, deepstack

    print(f"\nConversion successful! DiffusionVL-Qwen3VL checkpoint saved at: {dest_path}")
    print("Load it with DiffusionVLQwen3VLForCausalLM.from_pretrained(<dest_path>).")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Convert a Hugging Face Qwen3-VL model to the DiffusionVL checkpoint format."
    )
    parser.add_argument(
        "--source_path",
        type=str,
        required=True,
        help="Path or name of the original Qwen3-VL model (e.g., 'Qwen/Qwen3-VL-2B-Instruct').",
    )
    parser.add_argument(
        "--dest_path",
        type=str,
        required=True,
        help="Path to save the converted DiffusionVL checkpoint.",
    )
    parser.add_argument(
        "--emit-sidecars",
        action="store_true",
        help="Also write the legacy split layout (duplicates the visual weights).",
    )
    args = parser.parse_args()
    convert_qwen3vl_to_diffusionvl(args.source_path, args.dest_path, args.emit_sidecars)
