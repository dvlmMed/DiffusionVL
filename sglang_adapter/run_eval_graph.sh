#!/usr/bin/env bash
# 仅用于已打 DiffusionVL 补丁的 SGLang 1.0.1。默认固定宽度解码，预填充保持 eager。
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
if (( $# < 3 )); then
    echo 'usage: run_eval_graph.sh qwen|openpangu MODEL_PATH PORT [SLOTS] [server args...]' >&2
    exit 2
fi
case $1 in
  qwen) launcher=run_server.sh; config=qwen3vl_w8_graph.yaml ;;
  openpangu) launcher=run_server_openpangu.sh; config=op8_w8_graph.yaml ;;
  *) echo 'model must be qwen or openpangu' >&2; exit 2 ;;
esac
model=$2 port=$3 slots=${4:-32}
[[ $slots =~ ^[1-9][0-9]*$ ]] || { echo 'SLOTS must be a positive integer' >&2; exit 2; }
shift "$(( $# >= 4 ? 4 : 3 ))"
export DIFFUSIONVL_DLLM_CONFIG="$here/$config"
export DIFFUSIONVL_MIN_PIXELS=${DIFFUSIONVL_MIN_PIXELS:-147456}
export DIFFUSIONVL_MAX_PIXELS=${DIFFUSIONVL_MAX_PIXELS:-1048576}
export OMP_NUM_THREADS=${OMP_NUM_THREADS:-4} MKL_NUM_THREADS=${MKL_NUM_THREADS:-4}
export MAX_JOBS=${MAX_JOBS:-4}
if [[ -d ${CUDA_HOME:-/usr/local/cuda}/bin ]]; then
    export CUDA_HOME=${CUDA_HOME:-/usr/local/cuda}
    export PATH="$CUDA_HOME/bin:$PATH"
fi
exec bash "$here/$launcher" "$model" "$port" \
  --max-running-requests "$slots" --mem-fraction-static 0.40 \
  --cuda-graph-backend-decode full --cuda-graph-max-bs-decode "$slots" "$@"
