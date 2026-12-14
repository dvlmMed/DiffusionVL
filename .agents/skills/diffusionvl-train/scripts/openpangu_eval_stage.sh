#!/bin/bash
# MedEvalKit evaluation of a packaged OpenPangu-VL DiffusionVL checkpoint (called by
# openpangu_train_eval_chain.sh, or by hand):
#   RUN_NAME=<id> RUN_DIR=<packaged ckpt dir> bash openpangu_eval_stage.sh
#
# Env (defaults in brackets):
#   BASE [<data root>/outputs/openpangu_chain]   results go to $BASE/eval_results/$RUN_NAME (override EVAL_OUT)
#   GPUS [4,5,6,7]   DATASETS ["SLAKE VQA_RAD PATH_VQA PMC_VQA"]   EVAL_BATCH_SIZE [1]
#   EVALKIT [/public/users/xuemaixuan/codes/MedEvalKit_v2]
#   DATASETS_PATH [/public/users/fuxiaojin/codes/medical_RL-main/data/raw]
#   EVAL_MEM_CAP_GB=<n>   cap every worker's allocator (use when another job shares the GPUs)
#   DRY_RUN=1             write the yaml and print the worker commands, run nothing
#
# EVAL_BATCH_SIZE stays 1 on purpose. In a 96-question SLAKE probe, batch 8 and 16 were 2.9-3.3x faster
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
EVAL_OUT=${EVAL_OUT:-$BASE/eval_results}
export CUDA_DEVICE_ORDER=PCI_BUS_ID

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
    model_name: DiffusionVL
    model_path: $RUN_DIR
EOF
echo "[eval $(date '+%F %T')] $YAML datasets=[$DS_LIST] gpus=[$GPU_LIST] eval_batch_size=$EVAL_BATCH_SIZE"

cd "$EVALKIT"
RUNNER=(run_eval_matrix.py)
CAP_ENV=()
if [ -n "${EVAL_MEM_CAP_GB:-}" ]; then   # neighbour present: every worker OOMs before it can squeeze it
  RUNNER=("$EVALKIT/.agents/skills/dvlm-parallel-eval/scripts/eval_capped.py")
  CAP_ENV=(GPU_MEM_CAP_GB="$EVAL_MEM_CAP_GB")
  echo "[eval] capped workers: ${EVAL_MEM_CAP_GB} GB each"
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
