#!/usr/bin/env python3
"""Migrate a legacy split DiffusionVL checkpoint to the merged layout.

Older conversions wrote four files:

  model.safetensors              language model (keys already model.* / lm_head.*)
  vision_tower.safetensors       visual backbone (blocks.*, patch_embed.*, pos_embed.*)
  projector.safetensors          main merger (linear_fc*, norm.*)
  deepstack_merger.safetensors   DeepStack mergers (deepstack_merger_list.*)

Both the training loader and the self-contained
modeling_diffusionvl_qwen3_vl.py want a single HF from_pretrained load with:

  model.vision_tower.vision_tower.{blocks,patch_embed,pos_embed,deepstack_merger_list}.*
  model.mm_projector.merger.*

This script remaps the sidecar keys into a second shard, points
model.safetensors.index.json at both shards, and adds the mm_* config fields
that make the visual submodules exist before the state dict is applied. The
original 16G LM file is only renamed, not rewritten. The end state matches what
convert_qwen3vl_to_diffusionvl.py now writes directly, so this is only needed
for checkpoints produced before that change.

The sidecars are removed once merged: leaving both copies in place stores the
visual weights twice and forces the loader to guess which is authoritative.

Usage:
    python merge_split_ckpt_for_hf.py --ckpt_path /path/to/Qwen3-VL-8B-Instruct-AR2Diffusion
"""

from __future__ import annotations

import argparse
import json
import os
import shutil

from safetensors import safe_open
from safetensors.torch import save_file

from convert_qwen3vl_to_diffusionvl import visual_stack_config

VISION_MODULE_PREFIX = "model.vision_tower.vision_tower."
PROJECTOR_MODULE_PREFIX = "model.mm_projector.merger."

LM_SHARD = "model-00001-of-00002.safetensors"
VIS_SHARD = "model-00002-of-00002.safetensors"
INDEX_NAME = "model.safetensors.index.json"


def _keys(path: str) -> list[str]:
    with safe_open(path, framework="pt") as f:
        return list(f.keys())


def _load_remap(path: str, prefix: str) -> dict:
    out = {}
    with safe_open(path, framework="pt") as f:
        for key in f.keys():
            out[prefix + key] = f.get_tensor(key)
    return out


def _drop_sidecars(ckpt_path: str) -> None:
    """Remove the split-layout copies now that the shards are authoritative."""
    for name in (
        "vision_tower.safetensors",
        "projector.safetensors",
        "deepstack_merger.safetensors",
        # Presence of this file is what marks a checkpoint as split layout.
        "vision_config.json",
    ):
        path = os.path.join(ckpt_path, name)
        if os.path.isfile(path):
            os.remove(path)
            print(f"  removed {name}")


def _update_config(ckpt_path: str) -> None:
    """Add the mm_* fields so the visual submodules are built before loading."""
    config_path = os.path.join(ckpt_path, "config.json")
    if not os.path.isfile(config_path):
        print("WARNING: no config.json; visual mm_* fields not written")
        return

    with open(config_path, "r") as f:
        cfg = json.load(f)
    cfg["mm_vision_tower"] = ckpt_path
    cfg.update(visual_stack_config(cfg.get("vision_config", {})))
    with open(config_path, "w") as f:
        json.dump(cfg, f, indent=2, ensure_ascii=False)
        f.write("\n")
    print("  updated config.json with mm_* visual stack fields")


def merge(ckpt_path: str, keep_sidecars: bool = False) -> None:
    ckpt_path = os.path.abspath(ckpt_path)
    lm_src = os.path.join(ckpt_path, "model.safetensors")
    lm_shard = os.path.join(ckpt_path, LM_SHARD)
    vis_src = os.path.join(ckpt_path, "vision_tower.safetensors")
    proj_src = os.path.join(ckpt_path, "projector.safetensors")
    ds_src = os.path.join(ckpt_path, "deepstack_merger.safetensors")
    vis_shard = os.path.join(ckpt_path, VIS_SHARD)
    index_path = os.path.join(ckpt_path, INDEX_NAME)

    if not os.path.isfile(vis_src):
        raise FileNotFoundError(f"Missing {vis_src}")
    if not os.path.isfile(proj_src):
        raise FileNotFoundError(f"Missing {proj_src}")

    # Already merged? Still reconcile the config and the duplicate sidecars.
    if os.path.isfile(index_path) and os.path.isfile(lm_shard) and os.path.isfile(vis_shard):
        print(f"Index + shards already present in {ckpt_path}; reconciling config.")
        _update_config(ckpt_path)
        if not keep_sidecars:
            _drop_sidecars(ckpt_path)
        return

    if not os.path.isfile(lm_src) and os.path.isfile(lm_shard):
        print(f"LM shard already renamed: {LM_SHARD}")
    elif os.path.isfile(lm_src):
        print(f"Renaming model.safetensors -> {LM_SHARD}")
        os.rename(lm_src, lm_shard)
    else:
        raise FileNotFoundError(f"Missing language weights: {lm_src} or {lm_shard}")

    print("Remapping vision / projector / DeepStack keys...")
    visual = _load_remap(vis_src, VISION_MODULE_PREFIX)
    visual.update(_load_remap(proj_src, PROJECTOR_MODULE_PREFIX))
    if os.path.isfile(ds_src):
        visual.update(_load_remap(ds_src, VISION_MODULE_PREFIX))
    else:
        print("WARNING: deepstack_merger.safetensors not found")

    print(f"  visual shard tensors: {len(visual)}")
    save_file(visual, vis_shard)
    print(f"  wrote {VIS_SHARD} ({os.path.getsize(vis_shard) / 1e9:.2f} GB)")
    del visual

    weight_map = {k: LM_SHARD for k in _keys(lm_shard)}
    weight_map.update({k: VIS_SHARD for k in _keys(vis_shard)})
    total_size = os.path.getsize(lm_shard) + os.path.getsize(vis_shard)
    index = {
        "metadata": {"total_size": total_size},
        "weight_map": weight_map,
    }
    with open(index_path, "w") as f:
        json.dump(index, f, indent=2)
        f.write("\n")
    print(f"  wrote {INDEX_NAME}  ({len(weight_map)} tensors, {total_size / 1e9:.2f} GB)")

    # If an unsharded model.safetensors somehow remains, HF would load it and
    # skip the index — drop it.
    leftover = os.path.join(ckpt_path, "model.safetensors")
    if os.path.isfile(leftover):
        bak = leftover + ".premerge.bak"
        print(f"Moving leftover model.safetensors -> {os.path.basename(bak)}")
        shutil.move(leftover, bak)

    _update_config(ckpt_path)

    if not keep_sidecars:
        _drop_sidecars(ckpt_path)

    print(f"\nDone. Checkpoint at {ckpt_path} is loadable via from_pretrained.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ckpt_path", required=True)
    parser.add_argument(
        "--keep-sidecars",
        action="store_true",
        help="Keep the split vision/projector/deepstack files (stores the visual weights twice).",
    )
    args = parser.parse_args()
    merge(args.ckpt_path, keep_sidecars=args.keep_sidecars)


if __name__ == "__main__":
    main()
