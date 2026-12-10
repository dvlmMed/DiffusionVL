"""Check that an OpenPangu-VL DiffusionVL checkpoint is packaged for self-contained inference.

A trainer output directory is NOT loadable by AutoProcessor / AutoModelForCausalLM until
`scripts/diffusionvl_prepare/add_self_contained_to_ckpt.py --variant openpangu_vl` has been run
on it. This reads the files only (no GPU, no model load) and exits non-zero on the first problem.

Usage: python check_openpangu_ckpt.py <checkpoint_dir>
"""
import json
import os
import sys

EXPECTED_IDS = {  # key -> id; these are what the training side and the self-contained code agree on
    "image_token_id": 46005,
    "video_token_id": 144208,
    "mask_token_id": 46014,
    "eos_token_id": 45892,
    "pad_token_id": 2,
}
# Flat in the checkpoint root: transformers' dynamic module loader resolves sibling relative
# imports from the root, so nesting these in a sub-directory breaks loading.
REQUIRED_FILES = [
    "configuration_diffusionvl_openpangu_vl.py",
    "modeling_diffusionvl_openpangu_vl.py",
    "processing_diffusionvl_openpangu_vl.py",
    "configuration_openpangu_vl.py",
    "modeling_openpangu_embedded.py",
    "modeling_openpangu_vl.py",
    "imageprocessor_openpangu_vl.py",
    "tokenization_openpangu.py",
    "preprocessor_config.json",
    "tokenizer_config.json",
    "tokenizer.model",
    "chat_template.jinja",
]


def fail(msg):
    print(f"FAIL: {msg}")
    sys.exit(1)


def main():
    if len(sys.argv) != 2:
        sys.exit(__doc__)
    p = sys.argv[1]
    if not os.path.isdir(p):
        fail(f"not a directory: {p}")

    missing = [f for f in REQUIRED_FILES if not os.path.isfile(os.path.join(p, f))]
    if missing:
        fail(f"missing files (run add_self_contained_to_ckpt.py --variant openpangu_vl): {missing}")
    has_weights = os.path.isfile(os.path.join(p, "model.safetensors")) or os.path.isfile(
        os.path.join(p, "model.safetensors.index.json"))
    if not has_weights:
        fail("no model.safetensors or model.safetensors.index.json")

    cfg = json.load(open(os.path.join(p, "config.json")))
    tok = json.load(open(os.path.join(p, "tokenizer_config.json")))

    if cfg.get("model_type") != "diffusionvl_openpanguvl":
        fail(f"model_type={cfg.get('model_type')!r}, expected 'diffusionvl_openpanguvl'")
    if not cfg.get("enable_bd3lm") or not cfg.get("bd3lm_block_size"):
        fail("bd3lm fields missing (enable_bd3lm / bd3lm_block_size)")
    for key, want in EXPECTED_IDS.items():
        if cfg.get(key) != want:
            fail(f"config.{key}={cfg.get(key)!r}, expected {want} (old trainer output? repackage it)")
    if cfg.get("tie_word_embeddings") is not False:
        fail("tie_word_embeddings must be false")
    missing_map = {"AutoConfig", "AutoModelForCausalLM", "AutoProcessor"} - set(cfg.get("auto_map", {}))
    if missing_map:
        fail(f"auto_map lacks {sorted(missing_map)}")
    if os.path.realpath(cfg.get("mm_vision_tower", "")) != os.path.realpath(p):
        fail(f"mm_vision_tower={cfg.get('mm_vision_tower')!r} does not point at this checkpoint")

    if tok.get("pad_token") != "</s>":
        fail(f"tokenizer pad_token={tok.get('pad_token')!r}, expected '</s>' (the generic flow writes <unk>)")
    if tok.get("add_bos_token") is not False or tok.get("add_eos_token") is not False:
        fail("tokenizer add_bos_token/add_eos_token must be false (chat template already adds <s>)")

    pre = json.load(open(os.path.join(p, "preprocessor_config.json")))
    if "OpenPangu" not in str(pre.get("image_processor_type", "")):
        fail(f"preprocessor_config is not the OpenPangu image processor: {pre.get('image_processor_type')!r}")

    print(f"OK: {p} (block_size={cfg['bd3lm_block_size']}, "
          f"pixels {cfg.get('min_pixels')}..{cfg.get('max_pixels')})")


if __name__ == "__main__":
    main()
