#!/usr/bin/env python3
"""Prepare a trained DiffusionVL checkpoint for HF trust_remote_code inference.

Copies the three self-contained .py files into the checkpoint directory and
adds the required `auto_map` (and bd3lm inference fields if missing) to
config.json. Supports both Qwen3-VL and Qwen3.5 checkpoints.

The Trainer only writes the weights and the tokenizer, so a freshly trained
checkpoint is also missing the image-processor config that AutoProcessor needs.
Those files are backfilled from the base checkpoint (by default the one
`mm_vision_tower` points at), and `mm_vision_tower` is then retargeted at the
checkpoint itself so it stops referring to the base model's visual weights.

Usage:
    # Qwen3-VL checkpoint:
    python add_self_contained_to_ckpt.py --ckpt_path /path/to/checkpoint --variant qwen3vl

    # Qwen3.5 checkpoint:
    python add_self_contained_to_ckpt.py --ckpt_path /path/to/checkpoint --variant qwen3_5
"""

import argparse
import glob
import json
import os
import shutil

# Files the Trainer does not save but inference needs. Copied from the base
# checkpoint only when absent, so anything the run saved itself always wins.
#
# vision_config.json is deliberately NOT in this list: it is the marker of the
# legacy split layout, and dropping it next to a checkpoint whose visual weights
# live in the main shard would make the loader prefer the base model's sidecar
# weights over the fine-tuned ones.
BACKFILL_FILES = [
    "preprocessor_config.json",  # required: AutoProcessor builds the image processor from it
    "generation_config.json",
    "merges.txt",
    "vocab.json",
]

VISUAL_WEIGHT_MARKERS = ("vision_tower", "mm_projector")


def _has_merged_visual_weights(ckpt_path):
    """True when the checkpoint's own shards carry the visual stack."""
    index = os.path.join(ckpt_path, "model.safetensors.index.json")
    if os.path.isfile(index):
        with open(index) as fp:
            keys = json.load(fp).get("weight_map", {}).keys()
        return any(m in k for k in keys for m in VISUAL_WEIGHT_MARKERS)

    shards = sorted(glob.glob(os.path.join(ckpt_path, "*.safetensors")))
    if not shards:
        return False
    try:
        from safetensors import safe_open
    except ImportError:
        return False
    for shard in shards:
        with safe_open(shard, framework="pt") as f:
            if any(m in k for k in f.keys() for m in VISUAL_WEIGHT_MARKERS):
                return True
    return False


VARIANTS = {
    "qwen3vl": {
        "files": [
            "configuration_diffusionvl_qwen3_vl.py",
            "modeling_diffusionvl_qwen3_vl.py",
            "processing_diffusionvl_qwen3_vl.py",
        ],
        "auto_map": {
            "AutoConfig": "configuration_diffusionvl_qwen3_vl.DiffusionVLQwen3VLConfig",
            "AutoModelForCausalLM": "modeling_diffusionvl_qwen3_vl.DiffusionVLQwen3VLForConditionalGeneration",
            "AutoProcessor": "processing_diffusionvl_qwen3_vl.DiffusionVLQwen3VLProcessor",
        },
        "model_type": "diffusionvl_qwen3vl",
        "mask_token_id": 151671,
    },
    "qwen3_5": {
        "files": [
            "configuration_diffusionvl_qwen3_5.py",
            "modeling_diffusionvl_qwen3_5.py",
            "processing_diffusionvl_qwen3_5.py",
        ],
        "auto_map": {
            "AutoConfig": "configuration_diffusionvl_qwen3_5.DiffusionVLQwen3_5Config",
            "AutoModelForCausalLM": "modeling_diffusionvl_qwen3_5.DiffusionVLQwen3_5ForConditionalGeneration",
            "AutoProcessor": "processing_diffusionvl_qwen3_5.DiffusionVLQwen3_5Processor",
        },
        "model_type": "diffusionvl_qwen3_5",
        "mask_token_id": 248319,
    },
    "openpangu_vl": {
        "files": [
            "configuration_diffusionvl_openpangu_vl.py",
            "modeling_diffusionvl_openpangu_vl.py",
            "processing_diffusionvl_openpangu_vl.py",
        ],
        # openPangu-VL has no transformers-native implementation, so its runtime
        # (vendored under train/llava/model/openpangu_remote) is shipped inside
        # the checkpoint. The files are copied FLAT next to the three above:
        # transformers' dynamic-module loader resolves their sibling relative
        # imports against the checkpoint root, which a nested package would break.
        "vendor_files": [
            "configuration_openpangu_vl.py",
            "modeling_openpangu_embedded.py",
            "modeling_openpangu_vl.py",
            "imageprocessor_openpangu_vl.py",
        ],
        "auto_map": {
            "AutoConfig": "configuration_diffusionvl_openpangu_vl.DiffusionVLOpenPanguVLConfig",
            "AutoModelForCausalLM": "modeling_diffusionvl_openpangu_vl.DiffusionVLOpenPanguVLForConditionalGeneration",
            "AutoProcessor": "processing_diffusionvl_openpangu_vl.DiffusionVLOpenPanguVLProcessor",
        },
        "model_type": "diffusionvl_openpanguvl",
        "mask_token_id": 46014,  # [unused21]
    },
}

# openPangu-VL token ids. A checkpoint trained before the config fix carries
# null image/video ids and pad_token_id 0, which must not survive packaging.
OPENPANGU_TOKEN_IDS = {
    "image_token_id": 46005,  # [unused19]
    "video_token_id": 144208,  # [unused32]
    "vision_start_token_id": 45986,  # [unused18]
    "vision_end_token_id": 46007,  # [unused20]
    "bos_token_id": 1,  # <s>
    "pad_token_id": 2,  # </s>
}
OPENPANGU_EOS_TOKEN_ID = 45892  # [unused10]
OPENPANGU_PAD_TOKEN = "</s>"
OPENPANGU_IMAGE_PROCESSOR_AUTO_MAP = {
    "AutoImageProcessor": "imageprocessor_openpangu_vl.OpenPanguVLImageProcessor",
}


def _write_json(path, obj):
    with open(path, "w") as f:
        json.dump(obj, f, indent=2, ensure_ascii=False)
        f.write("\n")


def normalize_openpangu_config(cfg):
    """Repair token-id fields of an openPangu-VL DiffusionVL config.json in place.

    Returns a list of "field: old -> new" strings for what changed.
    """
    changes = []

    def _set(container, key, value, label=None):
        if container.get(key) != value:
            changes.append(f"{label or key}: {container.get(key)!r} -> {value!r}")
            container[key] = value

    for key, value in OPENPANGU_TOKEN_IDS.items():
        _set(cfg, key, value)
    # eos may legitimately be a list; only repair a missing/null value.
    if cfg.get("eos_token_id") is None:
        _set(cfg, "eos_token_id", OPENPANGU_EOS_TOKEN_ID)
    # Tie-less lm_head: openPangu-VL never ties embeddings.
    _set(cfg, "tie_word_embeddings", False)

    text_cfg = cfg.get("text_config")
    if isinstance(text_cfg, dict):
        # The text config must not carry null ids that would be flattened onto
        # the outer config on load.
        for key in ("image_token_id", "video_token_id"):
            if text_cfg.get(key) is None:
                _set(text_cfg, key, OPENPANGU_TOKEN_IDS[key], label=f"text_config.{key}")
    return changes


def normalize_openpangu_tokenizer_config(tok_cfg):
    """Pin the openPangu tokenizer behaviour the model was trained with.

    * pad token `</s>` (id 2): an old generic training setup replaced it by `<unk>`;
    * no automatic BOS/EOS: the chat template already writes the literal `<s>`,
      and the tokenizer class would otherwise default to prepending `<s>` to every
      encoded chunk.
    """
    changes = []
    for key, value in (("pad_token", OPENPANGU_PAD_TOKEN), ("add_bos_token", False), ("add_eos_token", False)):
        if tok_cfg.get(key) != value:
            changes.append(f"{key}: {tok_cfg.get(key)!r} -> {value!r}")
            tok_cfg[key] = value
    return changes


def build_openpangu_preprocessor_config(cfg, existing=None):
    """preprocessor_config.json for the openPangu patch packer.

    The base checkpoint ships a *Qwen2VL* preprocessor config (temporal patch 2,
    do_resize, ...), which is the wrong recipe for openPangu's raw-patch format
    and must not be copied. Pixel limits follow the training run saved in config.json.
    """
    existing = existing or {}
    pp = {
        "image_processor_type": "OpenPanguVLImageProcessor",
        "auto_map": dict(OPENPANGU_IMAGE_PROCESSOR_AUTO_MAP),
    }
    keep_existing_limits = existing.get("image_processor_type") == "OpenPanguVLImageProcessor"
    for key, default in (("min_pixels", 50176), ("max_pixels", 3312400)):
        if keep_existing_limits and existing.get(key) is not None:
            pp[key] = int(existing[key])
        elif cfg.get(key) is not None:
            pp[key] = int(cfg[key])
        else:
            pp[key] = default
    return pp


def main():
    parser = argparse.ArgumentParser(description="Add self-contained inference files to a DiffusionVL checkpoint.")
    parser.add_argument("--ckpt_path", type=str, required=True, help="Path to the trained checkpoint directory.")
    parser.add_argument("--variant", type=str, default=None, choices=["qwen3vl", "qwen3_5", "openpangu_vl"],
                        help="Model variant. If not specified, auto-detect from config.json model_type.")
    parser.add_argument("--src_dir", type=str, default=None,
                        help="Directory containing the self-contained .py files (default: same dir as this script).")
    parser.add_argument("--vendor_dir", type=str, default=None,
                        help="openpangu_vl only: directory holding the vendored openPangu-VL runtime "
                             "(default: <repo>/train/llava/model/openpangu_remote).")
    parser.add_argument("--backfill_from", type=str, default=None,
                        help="Base checkpoint to copy missing processor/tokenizer files from "
                             "(default: whatever mm_vision_tower points at).")
    parser.add_argument("--no_backfill", action="store_true",
                        help="Skip backfilling missing processor/tokenizer files.")
    args = parser.parse_args()

    ckpt_path = args.ckpt_path
    if not os.path.isdir(ckpt_path):
        raise NotADirectoryError(f"Checkpoint directory not found: {ckpt_path}")

    src_dir = args.src_dir or os.path.dirname(os.path.abspath(__file__))

    # Auto-detect variant from config.json if not specified
    variant_key = args.variant
    if variant_key is None:
        config_path = os.path.join(ckpt_path, "config.json")
        if os.path.exists(config_path):
            with open(config_path) as f:
                cfg = json.load(f)
            mt = cfg.get("model_type", "")
            if "openpangu" in mt:
                variant_key = "openpangu_vl"
            elif "qwen3_5" in mt:
                variant_key = "qwen3_5"
            elif "qwen3vl" in mt or "qwen3_vl" in mt:
                variant_key = "qwen3vl"
            elif "qwenvl" in mt:
                variant_key = "qwen3vl"
        if variant_key is None:
            variant_key = "qwen3vl"
        print(f"Auto-detected variant: {variant_key}")

    variant = VARIANTS[variant_key]

    # --- Step 1: Copy the three self-contained .py files ---
    print("Copying self-contained files...")
    for fname in variant["files"]:
        src = os.path.join(src_dir, fname)
        dst = os.path.join(ckpt_path, fname)
        if not os.path.exists(src):
            raise FileNotFoundError(f"Source file not found: {src}")
        shutil.copy2(src, dst)
        print(f"  - {fname}")

    vendor_files = variant.get("vendor_files", [])
    if vendor_files:
        vendor_dir = args.vendor_dir or os.path.normpath(
            os.path.join(src_dir, "..", "..", "train", "llava", "model", "openpangu_remote")
        )
        print(f"Copying vendored runtime files from {vendor_dir} ...")
        for fname in vendor_files:
            src = os.path.join(vendor_dir, fname)
            dst = os.path.join(ckpt_path, fname)
            if not os.path.exists(src):
                raise FileNotFoundError(f"Vendored runtime file not found: {src}")
            shutil.copy2(src, dst)
            print(f"  - {fname}")

    # --- Step 2: Update config.json with auto_map + bd3lm fields ---
    config_path = os.path.join(ckpt_path, "config.json")
    if not os.path.exists(config_path):
        raise FileNotFoundError(f"config.json not found in {ckpt_path}")

    with open(config_path, "r") as f:
        cfg = json.load(f)

    cfg["auto_map"] = variant["auto_map"]
    cfg.setdefault("enable_bd3lm", True)
    cfg.setdefault("bd3lm_block_size", 8)
    cfg.setdefault("mask_token_id", variant["mask_token_id"])
    cfg.setdefault("model_type", variant["model_type"])

    is_openpangu = variant_key == "openpangu_vl"
    if is_openpangu:
        for change in normalize_openpangu_config(cfg):
            print(f"Fixed config.json {change}")

    # --- Step 2a: Backfill the files the Trainer never wrote ---
    base_path = args.backfill_from or cfg.get("mm_vision_tower")
    # openPangu's base preprocessor_config.json is a Qwen2VL recipe; the
    # openPangu one is generated in Step 2c instead of being copied.
    backfill_files = [f for f in BACKFILL_FILES if not (is_openpangu and f == "preprocessor_config.json")]
    if not args.no_backfill:
        print("Backfilling missing processor/tokenizer files...")
        if not base_path or not os.path.isdir(base_path):
            print(f"  SKIPPED: base checkpoint not available ({base_path!r})")
        else:
            for fname in backfill_files:
                dst = os.path.join(ckpt_path, fname)
                if os.path.exists(dst):
                    print(f"  - {fname}: already present, keeping the checkpoint's own copy")
                    continue
                src = os.path.join(base_path, fname)
                if not os.path.exists(src):
                    print(f"  - {fname}: not in base checkpoint, skipping")
                    continue
                shutil.copy2(src, dst)
                print(f"  - {fname}: copied from base checkpoint")

    # --- Step 2b: Point mm_vision_tower at this checkpoint ---
    # The Trainer inherits the field from the base model, so a fine-tuned
    # checkpoint claims its visual weights live in the base checkpoint. That is
    # only harmless while the loader prefers the merged weights; make the
    # checkpoint self-describing instead.
    if _has_merged_visual_weights(ckpt_path):
        previous = cfg.get("mm_vision_tower")
        resolved = os.path.abspath(ckpt_path)
        if previous != resolved:
            cfg["mm_vision_tower"] = resolved
            print(f"Retargeted mm_vision_tower at this checkpoint (was {previous})")
    else:
        print("No visual weights in this checkpoint's shards; leaving mm_vision_tower as is.")

    with open(config_path, "w") as f:
        json.dump(cfg, f, indent=2, ensure_ascii=False)
        f.write("\n")
    print(f"Updated config.json: auto_map + bd3lm fields ({variant_key})")

    # --- Step 2b: Drop leftover Qwen3VL processor_class so AutoProcessor
    # uses auto_map (DiffusionVL processor) instead of loading a video tower.
    tokenizer_cfg_path = os.path.join(ckpt_path, "tokenizer_config.json")
    if os.path.exists(tokenizer_cfg_path):
        with open(tokenizer_cfg_path, "r") as f:
            tok_cfg = json.load(f)
        tokenizer_changed = tok_cfg.pop("processor_class", None) is not None
        if is_openpangu:
            for change in normalize_openpangu_tokenizer_config(tok_cfg):
                print(f"Fixed tokenizer_config.json {change}")
                tokenizer_changed = True
        if tokenizer_changed:
            _write_json(tokenizer_cfg_path, tok_cfg)
            print("Updated tokenizer_config.json")

    # --- Step 2c: Fix preprocessor_config.json ---
    preprocessor_cfg_path = os.path.join(ckpt_path, "preprocessor_config.json")
    if is_openpangu:
        # Never keep the base checkpoint's Qwen2VL preprocessor recipe: openPangu
        # uses a different patch packing. Regenerate it, preserving pixel limits
        # already tuned on an existing openPangu processor.
        existing = {}
        if os.path.exists(preprocessor_cfg_path):
            with open(preprocessor_cfg_path, "r") as f:
                existing = json.load(f)
        pp_cfg = build_openpangu_preprocessor_config(cfg, existing)
        _write_json(preprocessor_cfg_path, pp_cfg)
        print(f"Wrote preprocessor_config.json (OpenPanguVLImageProcessor, {pp_cfg['min_pixels']}-{pp_cfg['max_pixels']} pixels)")
    elif os.path.exists(preprocessor_cfg_path):
        with open(preprocessor_cfg_path, "r") as f:
            pp_cfg = json.load(f)
        if "processor_class" in pp_cfg:
            del pp_cfg["processor_class"]
            with open(preprocessor_cfg_path, "w") as f:
                json.dump(pp_cfg, f, indent=2, ensure_ascii=False)
                f.write("\n")
            print("Removed processor_class from preprocessor_config.json")

    video_pp_path = os.path.join(ckpt_path, "video_preprocessor_config.json")
    if os.path.exists(video_pp_path):
        os.remove(video_pp_path)
        print("Removed video_preprocessor_config.json")

    # --- Step 3: Check for preprocessor_config.json ---
    if not os.path.exists(preprocessor_cfg_path):
        print()
        print("WARNING: preprocessor_config.json not found in checkpoint!")

    print()
    print(f"Done! The checkpoint at {ckpt_path} is now loadable via trust_remote_code.")
    print()
    print("Example inference:")
    print("```python")
    print("from transformers import AutoModelForCausalLM, AutoProcessor")
    print(f'model = AutoModelForCausalLM.from_pretrained("{ckpt_path}", trust_remote_code=True, torch_dtype="bfloat16")')
    print(f'processor = AutoProcessor.from_pretrained("{ckpt_path}", trust_remote_code=True)')
    print("```")


if __name__ == "__main__":
    main()
