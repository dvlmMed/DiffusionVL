---
name: diffusionvl-train
description: >-
  Convert and fine-tune Qwen3-VL or OpenPangu-VL with AR2Diffusion/BD3-LM,
  package trained checkpoints, and run or benchmark DiffusionVL inference
  and evaluation. Use for DiffusionVL training launches, Hugging Face or
  SGLang inference, and MedEvalKit throughput or accuracy comparisons.
---

# DiffusionVL / AR2Diffusion training pipeline

Two model families share this repo. **Qwen3-VL** is the main line (Steps 1-4 below).
**OpenPangu-VL-7B** has its own chain, see
[OpenPangu-VL: convert → train → package → infer](#openpangu-vl-convert--train--package--infer)
at the end; read it instead of Steps 1-4 when the checkpoint is OpenPangu.

Qwen3-VL flow: **ms-swift Qwen3-VL checkpoint → AR2Diffusion base ckpt → finetune script → tmux 8-GPU training → verification**.

## 当前训推测速度策略（截至 2026-12-30）

以下数据来自本地 L20X 实测。选择方案前先确认目标是单条延迟、离线热态吞吐，还是包含启动和评分的全流程耗时。对比时固定模型权重、题单、物理 GPU、图像尺寸、EOS 和生成上限，并逐数据集记录得分。

### 训练

| 模型 | 实测采用的配置 | 参考速度 |
|---|---|---|
| Qwen3-VL | 8 卡，`PER_DEVICE_BS=4 GRAD_ACCUM=1 GRAD_CKPT=True`，BF16、ZeRO-2、扩散块 8。使用 PyTorch 2.10 或已验证的更新版本 | 20,080 条蒸馏数据的参考跑约 1.9 秒/优化步。先检查实际 PyTorch 版本，避免 2.9.x 的 BF16 Conv3d 慢路径 |
| OpenPangu-VL | 4 卡，`PER_DEVICE_BS=4 GRAD_ACCUM=2 GRAD_CKPT=True`，BF16、ZeRO-2、扩散块 8 | 1,024 条实测样本上 6.34 秒/优化步，对照每卡 8 条为 7.26 秒/步。共享卡若显存不足，参考每卡 1 条、累积 8 步的配置 |

以上优化步时间对应各自数据和全局 batch 32。启动入口见下文的 Qwen3-VL 步骤和 [OpenPangu-VL 训练章节](#openpangu-vl-convert--train--package--infer)。

单机减少卡数时，按 `GPU_NUM × PER_DEVICE_BS × GRAD_ACCUM = 32` 保持参考全局 batch。在每卡 4 条样本能装下的前提下，8、4、2、1 卡分别用 `GRAD_ACCUM=1/2/4/8`。同时设置 `CUDA_VISIBLE_DEVICES` 和训练脚本的 GPU 数参数，保留 `GRAD_CKPT=True`。单卡、双卡是换算配置，先跑少量优化步确认显存和速度。显存不足时，降低每卡样本数并相应增加累积步数。

### 推理

- 打包后先用 [单图 HF 推理](../../../infer_self_contained.py) 做正确性检查。已有 HF 批量流程可用 [按融合后 prompt 长度分桶的推理](../../../infer_self_contained_parallel.py)，以保持同批样本的块对齐。
- 单条短图请求、接受改变解码策略时，可用 [SGLang 基准报告](../../../sglang_adapter/REPORT.md) §2.3 的配置做速度预试。Qwen3-VL 的 `hybrid_qwen.yaml`（阈值 0.9、quota 3 步）在该报告的 256-token 固定长度探针为 129 tok/s。OpenPangu 的同表探针中 HF static 2 步为 83.4 tok/s，SGLang hybrid 为 55.8 tok/s。固定长度探针与正常 EOS、真实回答或大图场景应各自计时。OpenPangu block 8 的服务评测配置见该报告 §3.4，使用 `op8_threshold_canvas.yaml`（阈值 0.9、批量 confirm-fuse）。
- 已部署 SGLang 1.0.1 时，可按 [固定宽度图评测指南](../../../sglang_adapter/sg101/README.md) 使用单卡 BF16、Triton、固定宽度 8、eager prefill 和流式 MedEvalKit 客户端。96 并发是该轮四集全量测试的起点。Qwen 阈值 1.0、canvas 2048，OpenPangu 阈值 0.9、canvas 1024，均关闭 confirm-fuse。使用与模型族匹配的已打包权重。

### 正式评测和速度实验

- **四集正式评测**优先用 [评测阶段脚本](scripts/openpangu_eval_stage.sh) 的 `EVAL_MODE=ragged`。在空闲卡上每卡 1 个 worker，`RAGGED_SLOTS=64 RAGGED_OVERLAP=2 RAGGED_MAX_PROMPT=1792`。四集共 42,694 题的 4 卡实测端到端时间为 Qwen3-VL 15.6 分钟、OpenPangu-VL 21.6 分钟。共享卡可用脚本的 `EVAL_MODE=hf EVAL_BATCH_SIZE=1`，按显存预算设置 `EVAL_MEM_CAP_GB`。换评测集或像素上限时先检查融合后的最长 prompt。
- **Qwen3-VL 单卡热态速度实验**可从固定宽度 8、128 并发、静态池 0.40、阈值 1.0、`DVLM_FDFO_STEPS=9 DVLM_PREFILL_WAIT=2` 开始。2026-12-24 同卡 VQA_RAD 全量 451 题加 PMC_VQA 抽样 1,536 题的结果是 HF Ragged 11.004 题/秒、SGLang burst 14.449 题/秒、加 Tick 14.458 题/秒。计加载、建图、预热到退出分别为 214.4、210.0、212.6 秒，均未计判分。两组 SGLang 在 VQA_RAD 都比 HF 少答对 9 题。复现实验见 [burst](../../../sglang_adapter/sg101/burst/README.md) 和 [Tick](../../../sglang_adapter/sg101/burst/tick/README.md)。
- **OpenPangu-VL 单卡离线批评测**优先用 Ragged。该同卡题单上 Ragged 为 7.982 题/秒，SGLang 最快的合批复测为 7.516 题/秒，冷启动口径分别为 288.4 和 331.8 秒。九步、紧凑词表投影和分段视觉的结果留作独立实验。新配置进入正式评测前，用相同题单完成四集逐题复评，按每集可接受的精度差验收。


#### 按可用 GPU 数量选择评测配置

以下耗时均为 SLAKE、VQA_RAD、PATH_VQA、PMC_VQA 共 42,694 题的全流程实测。两个后端的记录来自各自的全量运行，适合估算排期。

| 空闲 GPU | HF Ragged | SGLang 1.0.1 固定宽度 8 | 已核实的全量耗时 |
|---|---|---|---|
| 1 张 | `GPUS=0`，每卡 1 个 worker | 1 卡 1 个服务，96 slots，使用流水客户端 | SGLang：Qwen3-VL 约 73 分钟，OpenPangu-VL 约 100 分钟 |
| 2 张 | `GPUS=0,1`，各卡处理独立分片 | 每卡 1 个服务，分别绑定端口 31000、31001，客户端分发请求 | 这两套配置暂无双卡四集全流程实测 |
| 4 张 | `GPUS=0,1,2,3`，各卡处理独立分片 | 每卡 1 个服务，使用 4 个不同端口 | HF Ragged：Qwen3-VL 15.6 分钟，OpenPangu-VL 21.6 分钟 |

Ragged 使用表中的 `GPUS` 值运行同一个评测入口，保留 `WORKERS_PER_GPU=1`：

```bash
RUN_NAME="$run_name" RUN_DIR="$ckpt" EVALKIT="$evalkit" DATASETS_PATH="$datasets_path" \
GPUS=0,1 EVAL_MODE=ragged WORKERS_PER_GPU=1 RAGGED_SLOTS=64 RAGGED_OVERLAP=2 \
  bash .agents/skills/diffusionvl-train/scripts/openpangu_eval_stage.sh
```

SGLang 多卡各自加载一份模型并分发请求。按 [SGLang 启动指南](../../../sglang_adapter/sg101/README.md) 配好虚拟环境和流水客户端，在独立终端各启动一个服务。双卡示例如下，`family` 取 `qwen` 或 `openpangu`：

```bash
# 终端 1
CUDA_VISIBLE_DEVICES=0 bash sglang_adapter/run_eval_graph.sh "$family" "$ckpt" 31000 96
# 终端 2
CUDA_VISIBLE_DEVICES=1 bash sglang_adapter/run_eval_graph.sh "$family" "$ckpt" 31001 96
```

在评测客户端设置 `SGLANG_EVAL_URLS=http://127.0.0.1:31000,http://127.0.0.1:31001`。单卡只填一个端点，四卡填四个端点。`SGLANG_EVAL_CONCURRENCY` 控制客户端总在途请求数，单卡实测用 96，多卡从 96 起按吞吐和显存调整。记录服务启动、正式推理和评分耗时，换卡数后先跑同题小样本检查再排全量。

原始记录在本机 `data/dvlm/outputs/diffusionvl_openpanguvl_combined224k/` 下。Ragged 四集见 `prep/REPORT_batch_inference.md`，SGLang 1.0.1 四集和同卡实验分别见 `sg101_20261223_zgllho/REPORT.md` 与其下的 `tick_20261224_g8PrZ3/night25/GPU3.md`。

## Environment facts (do not re-derive, these cost real debugging time)

- Repo: `/public/xuemaixuan/codes/DiffusionVL` (venv: `.venv/`, torch **2.10** is the validated training version)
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

## Reference Qwen3-VL training configuration

1. **Global batch = 32** (per_device 4 × accum 1 × 8 GPUs). It is the optimization
   contract with lr 1e-5 / cosine / warmup 0.03. Keep it fixed when comparing against the reference run. Revisit LR if you change the global batch.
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

---

# OpenPangu-VL: convert → train → package → infer

OpenPangu-VL-7B is a separate family (`model_type: diffusionvl_openpanguvl`): 34 layers,
hidden 4096, biased q/k/v/o, interleaved MRoPE `[10,27,27]`, no QK-norm / DeepStack /
sliding window. Its runtime is vendored in `train/llava/model/openpangu_remote/` because
transformers has no native implementation. Everything below was run end to end on full SLAKE
(see "Reference run"). Commands use the repo venv:

```bash
cd /public/users/xuemaixuan/codes/DiffusionVL
PY=.venv/bin/python      # transformers 5.x. Do not use the medevalkit_v2 env (4.57) for OpenPangu.
```

The `/home/noah/workspace` symlink points at `/public`, not `/public/users`, so
`/home/noah/workspace/xuemaixuan/...` does not exist on this host. Use `/public/users/xuemaixuan/...`
(`.venv/bin/torchrun` and other wrappers have a dead shebang for the same reason; use
`python -m torch.distributed.run`, which the training script already does).

## What differs from the Qwen3-VL chain

| Item | Qwen3-VL | OpenPangu-VL |
|---|---|---|
| Image in text | `<\|vision_start\|><\|image_pad\|><\|vision_end\|>` | native `[unused18][unused19][unused20]`; train and infer expand each image to `[45986, -200, 46007]` and splice vision features at `-200` |
| Image processor | normalises in the processor | `OpenPanguVLImageProcessor` returns raw 0-255 patches (width 588, temporal_patch_size 1) + `image_grid_thw=[1,gh,gw]`; normalisation is on the model side. The base `preprocessor_config.json` is a Qwen2VL recipe and must not be reused |
| Special ids | eos 151645 | image 46005, video 144208, mask 46014, eos 45892, pad 2 (`</s>`) |
| Tokenizer | | keep `add_bos_token=false`, `add_eos_token=false` (chat template already emits `<s>`), `pad_token="</s>"` |
| GPUs | 8 | 4 (script default `GPU_NUM=4`) |
| Global batch | 32 = 4 x 1 x 8 GPUs | 32 = per-device 4 x accum 2 x 4 GPUs |

## Step 1 — Convert OpenPangu-VL-7B → AR2Diffusion base

```bash
$PY scripts/diffusionvl_prepare/convert_openpanguvl_to_diffusionvl.py \
  --source_path <OpenPangu-VL-7B dir> \
  --dest_path /public/users/xuemaixuan/data/dvlm/ckpt/OpenPangu-VL-7B-AR2Diffusion
```

Result is 2 safetensors shards (18 GB) plus `projector.safetensors`, `vision_tower.safetensors`
and `vision_config.json`. The vision tower loader tries the `vision_tower.safetensors` sidecar
first, then a merged `model.safetensors`, then the shards in `model.safetensors.index.json`, so
the sidecars are optional. `--emit-sidecars` writes the legacy split layout (duplicates the
visual weights); skip it unless you need that layout. The existing base ckpt (converted
2026-11-03) already works for training, so reconvert only when the source model changes, and if you
do, repeat the Step 2 smoke (6 steps) before a long run.

## Step 2 — Train

```bash
bash train/scripts/diffusionvl_openpanguvl_finetune_dvlm_distill_20k.sh <num_node> <gpu_num> <run_name> [block_size=8] [epochs=5]
```

Defaults: ZeRO-2 (`scripts/zero2.json`), bf16, gradient checkpointing ON, lr 1e-5 cosine,
warmup 0.03, `model_max_length 8192`, block size 8, global batch 32. Keep gradient checkpointing
on at per-device 4: without it long batches OOM, same as the Qwen3 line.

Every path is derived from the script location and can be overridden by environment variable:

| Variable | Default | Use |
|---|---|---|
| `CUDA_VISIBLE_DEVICES` | `0,1,2,3` | pick GPUs; `CUDA_DEVICE_ORDER=PCI_BUS_ID` is set so indices match `nvidia-smi` |
| `PRETRAINED_CHECKPOINT` | `<data>/ckpt/OpenPangu-VL-7B-AR2Diffusion` | base from Step 1 |
| `DATA_PATH`, `IMAGE_FOLDER` | 20k distill ShareGPT json, `/home/noah/workspace/rocket/Dataset/dvlm_distill_qwen38` | data; the json holds absolute image paths |
| `OUTPUT_ROOT` | `<data>/outputs/diffusionvl_openpanguvl_dvlm_distill` | run dir is `$OUTPUT_ROOT/$RUN_NAME` |
| `PER_DEVICE_BS`, `GRAD_ACCUM` | 4, 2 | keep the product at 8 for global batch 32 on 4 GPUs |
| `MAX_STEPS` | -1 | set e.g. 6 for a smoke run |
| `SAVE_STRATEGY` | `epoch` | `no` for smoke |
| `DATALOADER_WORKERS` | 4 | |
| `DEEPSPEED_CFG` | `scripts/zero2.json` | |
| `TRAIN_ENTRY` | `llava/train/train_mem.py` | swap in a wrapper, see "Sharing GPUs" |
| `MASTER_PORT` | 29523 | pick a free one per concurrent job |

`train.py` auto-resumes from `checkpoint-*` in the run dir, so a new `RUN_NAME` is a fresh run.

The 20k distill json is ShareGPT, one image per row, `image` stored as a one-element list. Pull a
sub-slice by id prefix (SLAKE rows start `SLAKE_`) rather than using `SLAKE/train.json` from older
scripts: `/public/users/rocket/Dataset/dvlm_distill_qwen38/SLAKE/train.json` does not exist, and
`SLAKE/data.json` has the same 7278 ids but different answer text.

## Step 3 — Package the trainer output (required before inference or eval)

The trainer output is weights + tokenizer only. `AutoProcessor` cannot load it.

```bash
$PY scripts/diffusionvl_prepare/add_self_contained_to_ckpt.py \
  --ckpt_path <run_dir or run_dir/checkpoint-N> --variant openpangu_vl
$PY .agents/skills/diffusionvl-train/scripts/check_openpangu_ckpt.py <same path>   # must print OK
```

It copies the three `*_diffusionvl_openpangu_vl.py` files and flat-copies the vendored
`configuration_openpangu_vl.py`, `modeling_openpangu_embedded.py`, `modeling_openpangu_vl.py`,
`imageprocessor_openpangu_vl.py` into the checkpoint **root** (transformers resolves sibling
relative imports from the root, so nesting breaks loading). It also repairs old outputs
(`image_token_id`/`video_token_id` null, `pad_token_id` 0, `pad_token` `<unk>`), writes `auto_map`,
points `mm_vision_tower` at the checkpoint itself, and regenerates `preprocessor_config.json`.
`check_openpangu_ckpt.py` reads files only and exits 1 on the first problem, so run it after every
repackage, and again after anything that edits the config.

## Step 4 — Self-contained inference (smoke)

```bash
CUDA_VISIBLE_DEVICES=<gpu> $PY infer_self_contained_batch.py \
  --model_path <packaged ckpt> --data_path <json> --output_path <out.jsonl> \
  --num_samples 64 --gen_length 128 --steps 32 --temperature 0.0
```

- `infer_self_contained_batch.py` reads `row["image"]` as a **string**. Distill rows store a
  list, so for inference write a copy of the json with `image` set to `row["image"][0]`.
- `gen_length 128` truncates the answer, so `\boxed{}` extraction reads 0/N here. That is not a
  model fault; check the text instead (`ok=N fail=0`, no empty output, coherent English).
- Load warnings about `rope_parameters`, `cache_position` docstrings and `torch_dtype` are harmless.
- Measured on a shared L20X: 64 samples in 231 s (~3.6 s/sample, 128 tokens, 32 steps); the GPU
  went from 41.5 GB (neighbour only) to 59.9 GB, so this job added ~18.4 GB.

## Reference run (full SLAKE, 1 epoch)

| | |
|---|---|
| Data | 7278 SLAKE rows from the 20k distill json |
| Config | 4 GPUs x per-device 1 x accum 8 = global 32, 228 optimizer steps, ZeRO-2 |
| Result | `train_runtime` 4432 s (74 min), `train_loss` 2.807, logged loss 10.60 → 2.22 |
| Peak memory | ~112 GB/GPU in total during training: the neighbour's ~41 GB plus ~71 GB for this job, under the 72 GB per-process cap |
| Inference | 64/64 ok, 0 fail, 0 empty |
| MedEvalKit SLAKE test | 2094 q: total 55.2%, closed 76.6%, open 41.0% (en closed 74.0 / open 41.7; zh closed 79.0 / open 40.3), `\boxed` present in 94.6-99.1% of answers, avg 218 tokens |

Per-device batch was 1 (not 4) because the GPUs were shared; global batch stayed 32 through
`GRAD_ACCUM=8`. That is a 1-epoch smoke-grade result: it proves the chain, it is not a final model.

## Sharing GPUs with someone else's job

Use when the target GPUs already run another user's process. The aim is that **only your own
process can be the one that runs out of memory**, and that you can show the neighbour was not
touched. Slowing the neighbour may be acceptable (ask), losing it is not.

1. **Get the user's explicit consent to co-locate before launching.** An auto-mode classifier may
   block it as interfering with a workload, which is correct; do not route around the block.
2. **Record the neighbour first**: its PIDs (`nvidia-smi --query-compute-apps=pid,used_memory --format=csv`,
   then `ps -o pid,user,etime,cmd -p <pid>`), per-GPU memory, and its log path. Re-check the PIDs
   after every phase.
3. **Cap the allocator per process** so your process OOMs before the neighbour can be squeezed:
   `scripts/run_capped.py` (`torch.cuda.set_per_process_memory_fraction`). Inference/eval worker:
   `GPU_MEM_CAP_GB=40 $PY .agents/skills/diffusionvl-train/scripts/run_capped.py <script.py> <args>`.
   Training: `TRAIN_ENTRY=.agents/skills/diffusionvl-train/scripts/run_capped.py
   CAPPED_ENTRY=$PWD/train/llava/train/train_mem.py GPU_MEM_CAP_GB=72 bash train/scripts/...20k.sh ...`.
   Size the cap from the neighbour: it held ~41 GB/GPU, and my cap plus its memory must stay under
   the card total (139.8 GB). Training peaked at ~112 GB/GPU total, i.e. ~71 GB mine.
4. **Own process group + watchdog.** Start the job with `setsid` and find its real pgid with
   `ps -eo pid,pgid,cmd | grep <launcher>` (`$!` and `ps -p $!` right after `setsid ... &` can give a
   wrapper that exits, leaving an empty pgid). Then:
   `setsid nohup bash .agents/skills/diffusionvl-train/scripts/gpu_share_watchdog.sh <pgid> <log> 4,5,6,7 <foreign pids...> &`.
   It samples every 5 s and TERM/KILLs **only your pgid** if free memory on those GPUs drops below
   `MIN_FREE_MIB` (14000) or any neighbour PID disappears. Never `pkill`/`pgrep -f` broadly: many
   unrelated DiffusionVL jobs share this box. Never take a pgid from `pgrep -n` either (see the
   long-run section): it can return someone else's group.
5. **Throughput of the neighbour** (only if the user wants it protected): compare its step time
   window against its own baseline, but first rule out its own periodic eval/checkpoint steps.
   In the reference run a 300 s window looked like interference and was the neighbour's own eval step.
   When the user accepts slowdown, log it and do not kill your job over it.
6. **After the run**: neighbour PIDs alive, GPU memory back to its baseline, no process of yours
   left, watchdog log has no `WATCHDOG:` line.

If a Bash call is refused because the auto-mode classifier is unavailable, nothing ran. Verify with a
read-only command (`git status`, `ls`, `ps`) before retrying; do not assume it executed.

## OpenPangu long run: one-script chain (train → package → check → eval)

Three scripts in `scripts/` run a whole multi-epoch job. Start the chain inside tmux, then the watchdog.

```bash
DATA=/abs/path/train.json EPOCHS=3 RUN_NAME=openpanguvl_ep3 \
  bash .agents/skills/diffusionvl-train/scripts/openpangu_train_eval_chain.sh 2>&1 | tee -a chain.log
```

| Script | Does | Key env (default) |
|---|---|---|
| `openpangu_train_eval_chain.sh` | guard → train → package → `check_openpangu_ckpt.py` → eval | `DATA` (required), `BASE`, `RUN_NAME`, `EPOCHS` (3), `GPUS` (4,5,6,7), `PER_DEVICE_BS` (4), `GRAD_ACCUM` (2), `GRAD_CKPT` (True), `ALLOW_COEXIST`, `GPU_MEM_CAP_GB`, `EVAL_MEM_CAP_GB` (40), `EVAL_MODE` (`ragged`; falls back to `hf` when a neighbour is present, unless set), `SKIP_TRAIN`, `SKIP_EVAL` |
| `openpangu_eval_stage.sh` | writes the MedEvalKit yaml and runs it, alone or by hand. Works for OpenPangu-VL **and Qwen3-VL** checkpoints | `RUN_NAME`, `RUN_DIR` (required), `EVAL_MODE` (`ragged`; `hf` = old path), `CODE_DIR`, `DATASETS` (SLAKE VQA_RAD PATH_VQA PMC_VQA), `RAGGED_SLOTS` (64), `RAGGED_OVERLAP` (2), `RAGGED_MAX_PROMPT` (1792), `RAGGED_MEM_CAP_GB` (100), `EVAL_BATCH_SIZE` (1, hf only), `WORKERS_PER_GPU` (1), `EVAL_MEM_CAP_GB` (hf only), `DRY_RUN=1` |
| `floor_watchdog.sh` | `<my_pgid> <log> <gpus>`; stops only your pgid when free memory stays below `MIN_FREE_MIB` | `MIN_FREE_MIB` (8000; `0` = log only, never signals), `CONSEC` (2) |

Abort codes of the chain, all before anything launches: 2 = `n_gpus x PER_DEVICE_BS x GRAD_ACCUM` is not 32,
3 = target GPUs busy and `ALLOW_COEXIST` unset (it lists the PIDs), 4 = neighbour present but `GPU_MEM_CAP_GB`
unset. Do not edit a chain script while it runs: bash reads it incrementally. That is why the eval stage is a
separate file that can still be changed mid-run.

**Why per-device 4, accum 2, gradient checkpointing on** (4 GPUs of 143.8 GB, global batch 32, measured):

| Config | Worst-case 128 rows (biggest images, longest text) | Real data, 1024-row sample |
|---|---|---|
| pd4 + checkpointing | peak ~77 GB, 10.6 s/step | 6.34 s/step, peak 73-80 GB |
| pd8 + checkpointing | peak ~126 GB, 14.8 s/step | 7.26 s/step, peak 80-99 GB |
| pd4, no checkpointing | OOM at 142.8 GB on 3 of 4 GPUs | not run |

So memory use stays near 55% of the card by design; a larger batch is slower and risks OOM hours in. Eval
workers peak at 17-28 GB, so eval does not fill the card either.

**Run size facts** (224,664 rows): 7,020 steps/epoch (`drop_last`), 21,063 steps for 3 epochs, about 6 s/step
alone. A neighbour training job at 100% util on the same GPUs doubled that to 13-14 s/step. Each
`checkpoint-N` is ~131 GB (115 GB DeepSpeed optimizer state, 17 GB weights) and `save_total_limit` is 5.
`SAVE_STRATEGY=epoch` means **no checkpoint exists until the end of epoch 1**; a crash before then loses
everything. Add `--save_steps` in the training script if that risk matters more than the disk.

**Eval = ragged continuous batching by default** (`EVAL_MODE=ragged`; see "Eval stage: ragged" below). The notes
that follow about batch size and workers per GPU describe the old `EVAL_MODE=hf` path.

**Eval batch size stays 1 (hf mode).** In a 96-question SLAKE probe, batch 8 and 16 were 2.9-3.3x faster, but the final
`\boxed{}` answer differed from batch 1 on ~30% of questions (BD3 right-pads the batch to one `prompt_len`),
with similar exact-match accuracy (57, 60, 59 of 96). Scores are only comparable at the same batch size.

**More eval workers per GPU** (`WORKERS_PER_GPU`, wrapper `eval_multiworker.py` in the MedEvalKit
`dvlm-parallel-eval` skill; `run_eval_matrix.py` itself rejects duplicate `gpus`). Measured with 120 SLAKE
questions at batch 1 on idle L20X cards: 1 worker 0.299 q/s, 2 workers 0.363 (+21%), 3 and 4 workers 0.371
(+24%), each worker ~18 GB, answers identical to one worker (120/120). So use 2 or 3, not more. It only
helps on a card nobody else is using: with a neighbour already at 100% util the extra workers just take
its time slices. It was never run end to end; the dry run printed 12 chunks over GPUs 4-7 as expected.
If another user's job is on the same GPUs, ask them first and add `EVAL_MEM_CAP_GB`.

### Eval stage: ragged (default), OpenPangu-VL and Qwen3-VL

`openpangu_eval_stage.sh` now evaluates with the ragged engine of the MedEvalKit `dvlm-parallel-eval` skill
(`scripts/eval_ragged.py`, `model_name: DiffusionVL_Ragged`). Each row keeps its own BD3 block alignment; only the
decode step is batched over `RAGGED_SLOTS` slots, with CUDA graphs. Setting used for all numbers below:
GPUs 4-7, 1 worker per GPU, `RAGGED_SLOTS=64`, `RAGGED_OVERLAP=2`, `RAGGED_MAX_PROMPT=1792`, `GPU_MEM_CAP_GB=100`,
reasoning, 8 diffusion steps, `low_confidence_static`, `max_new_tokens=1024`, temperature 0, seed 42,
`min_pixels=147456`, `max_pixels=1048576`, no LLM judge. The stage script sets these; override with the env vars above.

| Model | Baseline | Four datasets (42,694 questions), 4 GPUs | Accuracy vs baseline |
|---|---|---|---|
| OpenPangu-VL (`openpanguvl_combined224k_ep3`) | HF batch 1 | generation ~10 h 02 min -> ~20 min; end to end 10 h 05 min -> 21.6 min | within +-1.1 pt on every dataset, McNemar p >= 0.36 |
| Qwen3-VL (rocket `..._slake_rad_onevision`) | HF batch 64 | generation 98.2 min -> 14.3 min (6.9x); end to end 94.4 -> 15.6 min | SLAKE/PATH_VQA/PMC_VQA within 1.1 pt (p >= 0.23); VQA_RAD +4.9 pt (p = 0.014), see below |

- **What "accurate" means here.** Bit-exact only at S=1: Qwen3-VL ragged S=1 equals HF single-question decoding
  token for token on 32/32 questions. At S>1 bf16 matmuls depend on how many rows are in the batch, so exact text
  matches batch 1 on only 25-45% of answers (OpenPangu 25-37%; Qwen3-VL SLAKE/VQA_RAD 45%), while for OpenPangu the
  final answer still matches on 79-90% and accuracy matches within noise.
  The same config rerun gives identical text.
- **The baseline is noisy too.** For Qwen3-VL the VQA_RAD gap came from HF batch 64, not from ragged: batch 1 scored
  49.45%, ragged 50.33% (p = 0.54), batch 64 45.45% (p = 0.044 against batch 1). The likely cause is right padding
  moving block boundaries (not isolated by an ablation). Compare scores only at the same setting, and expect
  several points of batch-size noise on small datasets when the baseline is batch 64.
- **GPUs must be idle.** The stage exits 3 when any process is on `GPUS`, and workers exit 4 if one appears or free
  memory drops below 8 GB. Nobody else's process is ever signalled. Next to a neighbour use `EVAL_MODE=hf` with
  `EVAL_MEM_CAP_GB` and get the neighbour owner's consent first (see "Sharing GPUs").
- **Qwen3-VL checkpoints.** Rocket training outputs contain no `modeling_/configuration_/processing_*.py`: set
  `CODE_DIR` to a directory of the same training family (check the files' md5 against the pre-training
  checkpoint). `Qwen3-VL-8B-LLM-SFT-1ep/3ep-AR2Diffusion` contain `processor_config.json`, which makes
  `AutoProcessor` load the stock `Qwen3VLProcessor`; that class does not replace `<image>`, so the image is dropped
  (`expected 1 image placeholders, got 0`). Whenever either case applies, the stage script builds a symlink view in
  `$BASE/ckpt_view/$RUN_NAME` with `make_ckpt_view.py` and evaluates that; the source checkpoint is untouched.
  The worker log line `[ragged-adapter] engine=...` and `processor=... 自检通过` confirms the right engine and processor.
- **Prompt length.** Anything over `RAGGED_MAX_PROMPT` stops the whole worker. 1792 covers the four standard
  datasets (longest prompt 1449 for OpenPangu, 1109 for Qwen3-VL). For other datasets or pixel limits run
  `prescan_prompt_len.py` (CPU only) first.
- **Not covered:** `temperature > 0`, `remasking_strategy` other than `low_confidence_static`,
  `diffusion_steps != 8`, vLLM. Qwen3-VL was validated on one checkpoint, one run per setting.
- Full measurements and the porting notes: `prep/REPORT_batch_inference.md` sections 9-11 under
  `/public/users/xuemaixuan/data/dvlm/outputs/diffusionvl_openpanguvl_combined224k/`.

**Train/test overlap.** Check it before quoting a score. For the combined 224k set: SLAKE (image, question)
overlap 0; PMC_VQA 16,313 of 34,823 test questions appear verbatim with the same image in training;
OmniMedVQA 81,226 of 88,996 eval images are in training. Those benchmarks do not measure generalisation here.

**Watchdog.** `floor_watchdog.sh` ignores a neighbour finishing, unlike `gpu_share_watchdog.sh`. Start it with
the pgid read from `ps -o pgid= -p <chain bash pid>`, via `setsid nohup`. It refuses pgid < 2, non-numeric
values and its own group. With `MIN_FREE_MIB=0` it only logs, and an OOM then hits whichever process allocates
first, yours included; the 90 GB allocator cap in `run_capped.py` is a separate switch and still applies.

**Never find a pgid with `pgrep -n` / `pgrep -f` / `ps | grep` when testing a watchdog.** A test that aimed the
watchdog at `pgrep -n -x sleep` signalled an unrelated, older process group (TERM, then KILL 20 s later).
Test it with a group you create and read back yourself: `setsid bash -c 'echo $$ > /tmp/t.pid; exec sleep 120' &`,
then `P=$(cat /tmp/t.pid)` and check `ps -o pid=,pgid=,cmd= -p $P` shows pgid equal to pid and `sleep 120`
before passing `$P` as the watchdog's pgid. `MIN_FREE_MIB=0` never signals, so it cannot test the kill path.

## OpenPangu failure triage

- **Processor/model fails to load, `auto_map` or import error** → checkpoint not packaged, or
  packaged by an older script. Run Step 3 and `check_openpangu_ckpt.py`.
- **Output is repeated tokens / disagrees with training** → old config with null image/video ids or
  `pad_token_id` 0. Repackage.
- **`expected N image placeholders, got M`** → the prompt used a `{"type":"image"}` block instead of
  the literal `<image>` marker; the processor then drops the image and the model answers blind.
- **Multi-GPU inference "device mismatch"** → the vision tower is pinned to one device in
  `from_pretrained`; load on a single GPU.
- **Eval stage exits 3 ("ragged mode needs idle GPUs")** → another process is on `GPUS`. Wait, pick other GPUs, or
  use `EVAL_MODE=hf EVAL_MEM_CAP_GB=<n>` with the owner's consent.
- **`没有把 <image> 换成 -200` at eval start** → `RUN_DIR` points at a Qwen3-VL directory with
  `processor_config.json` and the view was bypassed; run the stage script (it builds the view) or `make_ckpt_view.py`.
- **`ModuleNotFoundError` for `pylatexenc`/`rouge`/`pydash`/`blobfile` in MedEvalKit** → see the
  `dvlm-parallel-eval` skill (OpenPangu section) rather than pip-installing into this venv.
- **`torchrun: cannot execute: required file not found`** → dead shebang from the mount path; use
  `python -m torch.distributed.run`.
