---
name: diffusionvl-train
description: >-
  Convert Qwen3-VL checkpoints (e.g. ms-swift SFT outputs) to the AR2Diffusion /
  DiffusionVL format, prepare finetune scripts, and launch 8-GPU AR2Diffusion training
  in tmux on this machine. Use whenever the user mentions AR2Diffusion, DiffusionVL,
  converting a checkpoint for diffusion training, dvlm/distill finetuning, or asks to
  "拉起/启动训练" for the medical VLM training pipeline — even if they only give a
  checkpoint path.
---

# DiffusionVL / AR2Diffusion training pipeline

End-to-end flow: **ms-swift Qwen3-VL checkpoint → AR2Diffusion base ckpt → finetune script → tmux 8-GPU training → verification**.

## Environment facts (do not re-derive, these cost real debugging time)

- Repo: `/public/xuemaixuan/codes/DiffusionVL` (venv: `.venv/`, torch **2.10+** required)
- **Never run vision training on torch 2.9.x** — its Conv3d bf16 regression routes the
  Qwen3-VL patch-embed to `slow_conv_dilated3d` and makes steps ~20× slower (36s vs 1.9s).
  If steps are suddenly ~30s+, check `python -c "import torch; print(torch.__version__)"`.
- tmux lives at `/home/noah/miniconda3/bin/tmux` (NOT in PATH; a libtinfo warning on
  stderr is harmless).
- Shared GPU box (8× L20X, 139.8GB). Always `nvidia-smi` before launching. Processes
  named `Kill Me::EngineCore` are another user's vLLM fleet and are killable by that
  machine's convention — but confirm with the user first.
- Expected healthy training: **~1.9s/step, 8×100% GPU util, 47-50GB/GPU**. 3135 steps
  (20080 samples × 5 epochs ÷ global batch 32) ≈ 1.6h.

## Hard constraints

1. **Global batch = 32** (per_device 4 × accum 1 × 8 GPUs). It is the optimization
   contract with lr 1e-5 / cosine / warmup 0.03. Changing it requires re-tuning LR and
   breaks comparability — treat as out of scope unless the user explicitly asks.
2. **`GRAD_CKPT=True` (gradient checkpointing ON) at per_device=4.** Without it,
   long-sequence batches OOM (~111GB activations + fragmentation vs 139.8GB).
   Only disable if PER_DEVICE_BS is dropped to 2.
3. `train.py` **auto-resumes** if `checkpoint-*` exists in the output dir. A fresh
   RUN_NAME/output dir therefore means a fresh run — rely on this, don't add resume flags.

## Step 1 — Convert checkpoint (HF Qwen3-VL → AR2Diffusion)

Run the bundled helper (it verifies key prefixes, converts, adds self-contained code,
backfills tokenizer config, and checks the result):

```bash
/public/xuemaixuan/codes/DiffusionVL/.venv/bin/python \
  /public/xuemaixuan/codes/DiffusionVL/.agents/skills/diffusionvl-train/scripts/qwen3vl_to_ar2diffusion.py \
  --src <checkpoint dir or hub repo id> \
  --dest /public/xuemaixuan/data/dvlm/ckpt/<Name>-AR2Diffusion
```

Accepted sources — any standard HF Qwen3-VL layout (`model.language_model.*` /
`model.visual.*` tensor keys):
- **ms-swift full-SFT trainer checkpoints** (sharded + index + trainer files; tokenizer
  backfill kicks in)
- **original HuggingFace checkpoints** — local dir or hub repo id like
  `Qwen/Qwen3-VL-2B-Instruct` (auto-downloaded; honors `HF_ENDPOINT` for mirrors).
  May be a single non-sharded `model.safetensors`; tokenizer backfill is a no-op.
  Converting the original Instruct base this way reproduces
  `Qwen3-VL-8B-Instruct-AR2Diffusion` exactly.

Naming convention: `Qwen3-VL-8B-<lineage>-AR2Diffusion` (e.g. `Qwen3-VL-8B-LLM-SFT-1ep-AR2Diffusion`).

What "done" looks like (the script asserts all of this):
- 750 tensors routed (399 language + 327 vision tower + 6 merger + 18 deepstack + 1 lm_head), zero unmatched
- `config.json`: `model_type: diffusionvl_qwen3vl`, `architectures: [DiffusionVLQwen3VLForCausalLM]`, `mm_*` fields, `auto_map`, `bd3lm` fields
- Both layouts present: 2-shard `model-0000X-of-00002.safetensors` + index, AND sidecars
  (`vision_tower.safetensors`, `projector.safetensors`, `deepstack_merger.safetensors`,
  `vision_config.json`) — the training script's `--vision_tower` load path needs the sidecars
- Custom code files: `configuration_/modeling_/processing_diffusionvl_qwen3_vl.py`
- Tokenizer identical to the reference ckpt (eos/im_end 151645, `<|image_pad|>` 151655)

If the source is NOT a standard HF Qwen3-VL layout (`model.language_model.*` /
`model.visual.*` prefixes — the script's `--check-only` mode validates this cheaply),
stop and report: the converter only handles the standard layout. Tensor counts other
than the 8B reference (398/327/18/6/1) print a NOTE and continue — that means a
different model size (2B/4B), which is expected to work; `--check-only` first if unsure.

## Step 2 — Create the training script

Copy the canonical template and change exactly four things:

```bash
cp /public/xuemaixuan/codes/DiffusionVL/train/scripts/diffusionvl_qwen3vl_finetune_dvlm_distill.sh \
   /public/xuemaixuan/codes/DiffusionVL/train/scripts/<new_name>.sh
```

| Line | Template value | Change to |
|---|---|---|
| `PRETRAINED_CHECKPOINT` | `.../Qwen3-VL-8B-Instruct-AR2Diffusion` | the new ckpt dir from Step 1 |
| `OUTPUT_ROOT` | `.../outputs/diffusionvl_qwen3vl_dvlm_distill` | `.../outputs/diffusionvl_qwen3vl_<tag>_distill` |
| `RUN_NAME` default | `dvlm_distill_qwen38_sft_5ep` | `<tag>_distill_qwen38_sft_5ep` |
| `MASTER_PORT` default | `29515` | next free port (29516, 29517, …) |

Leave everything else untouched (data path, lr, epochs, batch, `GRAD_CKPT=True`,
`bd3lm_block_size 8`). Then `bash -n` the script.

Known template property: the resume-detection line ends with `|| true` — if you copy
from an older template lacking it, fresh output dirs will make the script die silently
right after the banner (`set -euo pipefail` + `ls` with no matches).

## Step 3 — Launch in tmux

```bash
# GPUs must be free first
nvidia-smi --query-gpu=index,memory.used --format=csv,noheader

/home/noah/miniconda3/bin/tmux new-session -d -s <session_name> \
  'bash /public/xuemaixuan/codes/DiffusionVL/train/scripts/<new_name>.sh'
```

Verify within ~10s (capture-pane or the new log under `<RUN_DIR>/logs/train/`):
banner shows the intended checkpoint path and either a `resume:` path or
`(no checkpoint in output_dir, fresh start)`.

## Step 4 — Confirm healthy training (~2.5 min after launch)

Check the newest log in `<RUN_DIR>/logs/train/`:
- steps advancing (e.g. `30/3135 ... 1.9X s/it`), loss decreasing from ~9-11
- `nvidia-smi`: 8×100% util, 47-50GB each
- no `Traceback`/`OutOfMemory` in the log

First launch after a torch version change recompiles DeepSpeed JIT extensions —
a few extra minutes of silent startup is normal, not a hang.

## Monitoring & handover cheatsheet

```bash
/home/noah/miniconda3/bin/tmux attach -t <session_name>   # detach: Ctrl+b d
tail -f <RUN_DIR>/logs/train/$(ls -t <RUN_DIR>/logs/train | head -1)
```

Failure triage learned the hard way:
- **tmux session gone + GPUs freed + no traceback** → another user killed the process
  tree (happened: a `monitor.py` supervisor clearing GPUs for its vLLM fleet). Check
  `nvidia-smi --query-compute-apps=pid,process_name,used_memory` for new occupants.
- **OOM at a long-sequence batch (~step 600+, 111GB allocated)** → someone disabled
  gradient checkpointing. Restore `GRAD_CKPT=True`.
- **~30-36s/step with ~50% GPU util and main thread pegged at 100% CPU** → torch 2.9.x
  Conv3d regression (see environment facts).
