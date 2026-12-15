#!/bin/bash
# OpenPangu-VL AR2Diffusion: train -> package -> check -> MedEvalKit eval, in one script.
# Start it inside tmux; it runs on the GPUs in $GPUS (default 4,5,6,7, PCI bus order).
#
#   DATA=<sharegpt.json> BASE=<output dir> bash openpangu_train_eval_chain.sh
#
# Required: DATA (training json, absolute image paths).
# Optional env (defaults in brackets):
#   BASE [<data root>/outputs/openpangu_chain]   RUN_NAME [openpanguvl_ep${EPOCHS}]   EPOCHS [3]
#   GPUS [4,5,6,7]   PER_DEVICE_BS [4]   GRAD_ACCUM [2]   GRAD_CKPT [True]   GLOBAL_BATCH [32]   MASTER_PORT [29531]
#   ALLOW_COEXIST=1  GPU_MEM_CAP_GB=<n>   run next to someone else's process (see Sharing GPUs in SKILL.md)
#   EVAL_MEM_CAP_GB [40]   per-worker cap for the eval stage, applied only if a neighbour is present then
#   SKIP_TRAIN=1  SKIP_EVAL=1   run only the later stages
#   (eval stage options: DATASETS, EVALKIT, RAGGED_*, see openpangu_eval_stage.sh)
#   EVAL_MODE [ragged]   eval stage engine. ragged needs idle GPUs; when a neighbour is present (ALLOW_COEXIST) the
#                        chain switches the eval stage to hf (capped, batch 1) unless you set EVAL_MODE yourself.
# The chain never kills anyone else's process. It aborts (exit 3) when GPUs are busy and ALLOW_COEXIST is unset.
# Global batch must equal GLOBAL_BATCH = n_gpus x PER_DEVICE_BS x GRAD_ACCUM (exit 2 otherwise).
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO="${REPO:-$(cd "$SCRIPT_DIR/../../../.." && pwd)}"
DATA_ROOT="${DATA_ROOT:-$(cd "$REPO/../../data/dvlm" 2>/dev/null && pwd || echo "$REPO/outputs")}"
: "${DATA:?set DATA to the training json}"
BASE="${BASE:-$DATA_ROOT/outputs/openpangu_chain}"
PY="$REPO/.venv/bin/python"

EPOCHS=${EPOCHS:-3}
GPUS=${GPUS:-4,5,6,7}
NGPU=$(awk -F, '{print NF}' <<<"$GPUS")
PER_DEVICE_BS=${PER_DEVICE_BS:-4}
GRAD_ACCUM=${GRAD_ACCUM:-2}
GRAD_CKPT=${GRAD_CKPT:-True}
GLOBAL_BATCH=${GLOBAL_BATCH:-32}
RUN_NAME=${RUN_NAME:-openpanguvl_ep${EPOCHS}}
MASTER_PORT=${MASTER_PORT:-29531}
RUN_DIR="$BASE/train_out/$RUN_NAME"

export CUDA_DEVICE_ORDER=PCI_BUS_ID
log() { echo "[chain $(date '+%F %T')] $*"; }

if [ $((NGPU * PER_DEVICE_BS * GRAD_ACCUM)) -ne "$GLOBAL_BATCH" ]; then
  log "ABORT: global batch is $((NGPU * PER_DEVICE_BS * GRAD_ACCUM)), expected $GLOBAL_BATCH"; exit 2
fi

# Processes of other jobs on my GPUs (matched by GPU uuid, so PCI-order indices are what you pass in GPUS).
foreign_on_gpus() {
  local uuids
  uuids=$(nvidia-smi --query-gpu=index,uuid --format=csv,noheader \
          | awk -F', ' -v g=",$GPUS," 'index(g, "," $1 ",") {print $2}')
  nvidia-smi --query-compute-apps=gpu_uuid,pid --format=csv,noheader | while IFS=', ' read -r u pid; do
    if grep -qx "$u" <<<"$uuids"; then echo "$pid"; fi
  done
}
guard() {  # $1 = stage; sets FOREIGN (pids, may be empty)
  FOREIGN=$(foreign_on_gpus | tr '\n' ' ')
  if [ -n "${FOREIGN// /}" ]; then
    if [ -z "${ALLOW_COEXIST:-}" ]; then log "ABORT($1): GPUs $GPUS are in use by pid(s): $FOREIGN"; exit 3; fi
    log "$1: co-existing with pid(s): $FOREIGN"
  fi
}

if [ -z "${SKIP_TRAIN:-}" ]; then
  guard train
  CAP_ENV=()
  if [ -n "${GPU_MEM_CAP_GB:-}" ]; then
    CAP_ENV=(TRAIN_ENTRY="$SCRIPT_DIR/run_capped.py" CAPPED_ENTRY="$REPO/train/llava/train/train_mem.py"
             GPU_MEM_CAP_GB="$GPU_MEM_CAP_GB")
  elif [ -n "${FOREIGN// /}" ]; then
    log "ABORT: neighbour present but GPU_MEM_CAP_GB is not set"; exit 4
  fi
  mkdir -p "$BASE"
  log "TRAIN start: run=$RUN_NAME epochs=$EPOCHS gpus=$GPUS per_device=$PER_DEVICE_BS accum=$GRAD_ACCUM ckpt=$GRAD_CKPT cap=${GPU_MEM_CAP_GB:-none}"
  env "${CAP_ENV[@]}" CUDA_VISIBLE_DEVICES="$GPUS" DATA_PATH="$DATA" OUTPUT_ROOT="$BASE/train_out" \
    PER_DEVICE_BS="$PER_DEVICE_BS" GRAD_ACCUM="$GRAD_ACCUM" GRAD_CKPT="$GRAD_CKPT" \
    SAVE_STRATEGY=epoch MASTER_PORT="$MASTER_PORT" \
    bash "$REPO/train/scripts/diffusionvl_openpanguvl_finetune_dvlm_distill_20k.sh" 1 "$NGPU" "$RUN_NAME" 8 "$EPOCHS"
  log "TRAIN done"
fi

# The trainer's final save lands in the run dir root; make it self-contained, then verify.
log "PACKAGE $RUN_DIR"
cd "$REPO"
$PY scripts/diffusionvl_prepare/add_self_contained_to_ckpt.py --ckpt_path "$RUN_DIR" --variant openpangu_vl
$PY "$SCRIPT_DIR/check_openpangu_ckpt.py" "$RUN_DIR"

if [ -z "${SKIP_EVAL:-}" ]; then
  guard eval
  EVAL_CAP=""
  MODE_FOR_EVAL=${EVAL_MODE:-ragged}
  if [ -n "${FOREIGN// /}" ]; then
    EVAL_CAP=${EVAL_MEM_CAP_GB:-40}
    if [ -z "${EVAL_MODE:-}" ]; then MODE_FOR_EVAL=hf; fi   # ragged workers refuse to share a GPU
  fi
  log "EVAL stage (mode=$MODE_FOR_EVAL cap=${EVAL_CAP:-none})"
  RUN_NAME="$RUN_NAME" RUN_DIR="$RUN_DIR" BASE="$BASE" GPUS="$GPUS" EVAL_MEM_CAP_GB="$EVAL_CAP" EVAL_MODE="$MODE_FOR_EVAL" \
    bash "$SCRIPT_DIR/openpangu_eval_stage.sh"
fi
log "CHAIN complete"
