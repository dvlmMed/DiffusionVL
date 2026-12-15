#!/bin/bash
# MedEvalKit evaluation of a packaged DiffusionVL checkpoint, OpenPangu-VL or Qwen3-VL (called by
# openpangu_train_eval_chain.sh, or by hand):
#   RUN_NAME=<id> RUN_DIR=<packaged ckpt dir> bash openpangu_eval_stage.sh
#
# EVAL_MODE [ragged]   ragged = continuous-batching BD3 engine of the dvlm-parallel-eval skill (model_name
#                        DiffusionVL_Ragged): ~22 min instead of ~10 h for the four datasets on 4 GPUs, accuracy
#                        within +-1.1 pt of batch 1 (OpenPangu, McNemar p>=0.36). Needs the GPUs to be idle:
#                        it aborts (exit 3) if any other process is on them, and its workers yield if one shows up.
#                      hf     = original DiffusionVL path (batch EVAL_BATCH_SIZE). Use it next to a neighbour.
#   The engine is picked from the model class (OpenPangu-VL or Qwen3-VL, RAGGED_ENGINE=auto).
#   RAGGED_SLOTS [64]  RAGGED_OVERLAP [2]  RAGGED_MAX_PROMPT [1792]  RAGGED_MEM_CAP_GB [100]
#     1792 covers SLAKE/VQA_RAD/PATH_VQA/PMC_VQA at max_pixels 1048576 (longest prompt 1449). For other datasets or
#     pixel limits run prescan_prompt_len.py first: a longer prompt kills the whole worker.
#   CODE_DIR [$RUN_DIR]  where to take modeling_/configuration_/processing_*.py from when RUN_DIR lacks them
#                        (rocket training outputs have none; use a sibling of the same training family).
#   When RUN_DIR has processor_config.json (Qwen3-VL SFT dirs: processor_class=Qwen3VLProcessor makes the
#   processor drop <image>) or lacks those .py files, a symlink view is built in $BASE/ckpt_view/$RUN_NAME with
#   make_ckpt_view.py and evaluated instead. The source checkpoint is never modified.
#
# Env (defaults in brackets):
#   BASE [<data root>/outputs/openpangu_chain]   results go to $BASE/eval_results/$RUN_NAME (override EVAL_OUT)
#   GPUS [4,5,6,7]   DATASETS ["SLAKE VQA_RAD PATH_VQA PMC_VQA"]   EVAL_BATCH_SIZE [1]
#   EVALKIT [/public/users/xuemaixuan/codes/MedEvalKit_v2]
#   DATASETS_PATH [/public/users/fuxiaojin/codes/medical_RL-main/data/raw]
#   WORKERS_PER_GPU [1]   workers per GPU. hf mode: 2 gave +21% and 3-4 gave +24% eval throughput at batch 1 with
#                         identical answers (each worker ~18 GB). Only worth it on GPUs nobody else uses:
#                         a neighbour already at 100% util leaves nothing to overlap. ragged mode: keep 1
#                         (1 x S64 was slightly faster than 2 x S32).
#   EVAL_MEM_CAP_GB=<n>   hf mode: cap every worker's allocator (use when another job shares the GPUs)
#   DRY_RUN=1             write the yaml and print the worker commands, run nothing
#
# EVAL_BATCH_SIZE (hf mode only) stays 1 on purpose. In a 96-question SLAKE probe, batch 8 and 16 were 2.9-3.3x faster
# but changed the final \boxed answer on ~30% of questions (BD3 right-pads the batch to one prompt_len),
# so scores are not comparable with batch-1 numbers. Raise it only if you accept that.
set -euo pipefail
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO="${REPO:-$(cd "$SCRIPT_DIR/../../../.." && pwd)}"
DATA_ROOT="${DATA_ROOT:-$(cd "$REPO/../../data/dvlm" 2>/dev/null && pwd || echo "$REPO/outputs")}"
BASE="${BASE:-$DATA_ROOT/outputs/openpangu_chain}"
EVALKIT="${EVALKIT:-/public/users/xuemaixuan/codes/MedEvalKit_v2}"
DATASETS_PATH="${DATASETS_PATH:-/public/users/fuxiaojin/codes/medical_RL-main/data/raw}"
PY="$REPO/.venv/bin/python"
: "${RUN_NAME:?set RUN_NAME}" "${RUN_DIR:?set RUN_DIR to the packaged checkpoint}"
GPUS=${GPUS:-4,5,6,7}
DATASETS=${DATASETS:-"SLAKE VQA_RAD PATH_VQA PMC_VQA"}
EVAL_BATCH_SIZE=${EVAL_BATCH_SIZE:-1}
WORKERS_PER_GPU=${WORKERS_PER_GPU:-1}
EVAL_MODE=${EVAL_MODE:-ragged}
case "$EVAL_MODE" in ragged|hf) ;; *) echo "EVAL_MODE must be ragged or hf, got '$EVAL_MODE'"; exit 2;; esac
EVAL_OUT=${EVAL_OUT:-$BASE/eval_results}
export CUDA_DEVICE_ORDER=PCI_BUS_ID

SKILL_SCRIPTS="$EVALKIT/.agents/skills/dvlm-parallel-eval/scripts"
MODEL_PATH="$RUN_DIR"
need_view=0
[ -e "$RUN_DIR/processor_config.json" ] && need_view=1
for pat in modeling_ configuration_ processing_; do
  compgen -G "$RUN_DIR/${pat}*.py" >/dev/null || need_view=1
done
if [ "$need_view" = 1 ]; then
  MODEL_PATH="$BASE/ckpt_view/$RUN_NAME"
  echo "[eval] building symlink view $MODEL_PATH (processor_config.json present or .py files missing in $RUN_DIR)"
  "$PY" "$SKILL_SCRIPTS/ragged/make_ckpt_view.py" "$MODEL_PATH" "$RUN_DIR" "${CODE_DIR:-$RUN_DIR}" >/dev/null
fi

if [ "$EVAL_MODE" = ragged ]; then
  # ragged workers abort on foreign processes anyway; fail early with the reason (matched by GPU uuid).
  UUIDS=$(nvidia-smi --query-gpu=index,uuid --format=csv,noheader | awk -F', ' -v g=",$GPUS," 'index(g, "," $1 ",") {print $2}')
  FOREIGN=$(nvidia-smi --query-compute-apps=gpu_uuid,pid --format=csv,noheader | while IFS=', ' read -r u pid; do
              if grep -qx "$u" <<<"$UUIDS"; then echo "$pid"; fi; done | tr '\n' ' ')
  if [ -n "${FOREIGN// /}" ]; then
    echo "[eval] ABORT: ragged mode needs idle GPUs $GPUS, found pid(s): $FOREIGN. Wait, or EVAL_MODE=hf EVAL_MEM_CAP_GB=<n>."
    exit 3
  fi
  MODEL_NAME=DiffusionVL_Ragged
else
  MODEL_NAME=DiffusionVL
fi

GPU_LIST=$(sed 's/,/, /g' <<<"$GPUS")
DS_LIST=$(echo $DATASETS | sed 's/ /, /g')
mkdir -p "$BASE"
YAML="$BASE/eval_$RUN_NAME.yaml"
cat > "$YAML" <<EOF
gpus: [$GPU_LIST]
datasets: [$DS_LIST]
datasets_path: $DATASETS_PATH
output_root: $EVAL_OUT
prepare_data: false
defaults:
  use_vllm: false
  seed: 42
  reasoning: true
  test_times: 1
  eval_batch_size: $EVAL_BATCH_SIZE
  max_new_tokens: 1024
  max_image_num: 8
  temperature: 0
  top_p: 1.0
  repetition_penalty: 1
  diffusion_steps: 8
  remasking_strategy: low_confidence_static
  diffusion_min_pixels: 147456
  diffusion_max_pixels: 1048576
judge:
  enabled: false
models:
  - id: $RUN_NAME
    model_name: $MODEL_NAME
    model_path: $MODEL_PATH
EOF
echo "[eval $(date '+%F %T')] $YAML mode=$EVAL_MODE datasets=[$DS_LIST] gpus=[$GPU_LIST] eval_batch_size=$EVAL_BATCH_SIZE"

cd "$EVALKIT"
RUNNER=(run_eval_matrix.py)
CAP_ENV=()
if [ "$EVAL_MODE" = ragged ]; then
  RUNNER=("$SKILL_SCRIPTS/eval_ragged.py")
  CAP_ENV=(RAGGED_SLOTS="${RAGGED_SLOTS:-64}" RAGGED_OVERLAP="${RAGGED_OVERLAP:-2}"
           RAGGED_MAX_PROMPT="${RAGGED_MAX_PROMPT:-1792}" GPU_MEM_CAP_GB="${RAGGED_MEM_CAP_GB:-100}"
           WORKERS_PER_GPU="$WORKERS_PER_GPU")
  echo "[eval] ragged: slots=${RAGGED_SLOTS:-64} overlap=${RAGGED_OVERLAP:-2} max_prompt=${RAGGED_MAX_PROMPT:-1792} cap=${RAGGED_MEM_CAP_GB:-100} GB workers/gpu=$WORKERS_PER_GPU"
elif [ -n "${EVAL_MEM_CAP_GB:-}" ]; then   # neighbour present: every worker OOMs before it can squeeze it
  RUNNER=("$SKILL_SCRIPTS/eval_capped.py")
  CAP_ENV=(GPU_MEM_CAP_GB="$EVAL_MEM_CAP_GB")
  echo "[eval] capped workers: ${EVAL_MEM_CAP_GB} GB each"
fi
if [ "$EVAL_MODE" = hf ] && [ "$WORKERS_PER_GPU" -gt 1 ]; then    # run_eval_matrix rejects duplicate gpus, so the wrapper expands the list
  RUNNER=("$SKILL_SCRIPTS/eval_multiworker.py")
  CAP_ENV+=(WORKERS_PER_GPU="$WORKERS_PER_GPU")
  echo "[eval] $WORKERS_PER_GPU workers per GPU"
fi
EXTRA=(--skip-prepare)
if [ -n "${DRY_RUN:-}" ]; then EXTRA+=(--dry-run); fi
# Thread limits: without them many workers x ~600 default OMP threads crash with libgomp "Thread creation failed".
# vendor_py holds pure-python pydash/pylatexenc/rouge/blobfile that the repo venv lacks (never pip-install there).
env "${CAP_ENV[@]}" OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 NUMEXPR_NUM_THREADS=2 \
  TOKENIZERS_PARALLELISM=false HF_HUB_OFFLINE=1 \
  PYTHONPATH="$EVALKIT/.agents/skills/dvlm-parallel-eval/vendor_py:$EVALKIT" \
  "$PY" "${RUNNER[@]}" --config "$YAML" "${EXTRA[@]}"
echo "[eval $(date '+%F %T')] done -> $EVAL_OUT/$RUN_NAME"
