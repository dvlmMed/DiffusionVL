#!/bin/bash
# Serve a DiffusionVL openPangu-VL checkpoint with SGLang's block-diffusion scheduler.
#
#   bash sglang_adapter/run_server_openpangu.sh <model_path> [port] [extra args...]
set -euo pipefail

MODEL_PATH=${1:?usage: run_server_openpangu.sh <model_path> [port] [extra args...]}
PORT=${2:-31001}
shift $(( $# >= 2 ? 2 : 1 ))

ROOT=$(cd "$(dirname "$0")/.." && pwd)
VENV=${DIFFUSIONVL_SGLANG_VENV:-/public/users/xuemaixuan/envs/sglang-venv}

# JIT compilation needs the venv's ninja even without `source activate`.
export PATH="$VENV/bin:$PATH"

export SGLANG_EXTERNAL_MODEL_PACKAGE=sglang_adapter
export SGLANG_EXTERNAL_MM_MODEL_ARCH=DiffusionVLOpenPanguVLForConditionalGeneration
export SGLANG_EXTERNAL_MM_PROCESSOR_PACKAGE=sglang_adapter
export PYTHONPATH="$ROOT${PYTHONPATH:+:$PYTHONPATH}"

# The per-image vision-embedding cache defaults to 100 MB; a 16k-token
# image embedding is ~133 MB, so every dLLM prefill chunk would re-run
# the vision tower (~50 min per long-image request). 4 GB holds several.
export SGLANG_VLM_CACHE_SIZE_MB=${SGLANG_VLM_CACHE_SIZE_MB:-4096}

# Default config: hybrid commit policy + block-causal canvas prefill (P1,
# PATCHES.md §6). Override with DIFFUSIONVL_DLLM_CONFIG, e.g.
#   op_hybrid.yaml             canvas off (A/B baseline)
#   op_low_confidence_parity.yaml  original threshold=1.0 parity policy
exec "$VENV/bin/python" -m sglang.launch_server \
    --model-path "$MODEL_PATH" \
    --trust-remote-code \
    --dtype bfloat16 \
    --dllm-algorithm LowConfidence \
    --dllm-algorithm-config "${DIFFUSIONVL_DLLM_CONFIG:-$ROOT/sglang_adapter/op_hybrid_canvas.yaml}" \
    --attention-backend triton \
    --mm-preprocess-cache-size-mb 0 \
    --disable-decode-cuda-graph --disable-prefill-cuda-graph \
    --mem-fraction-static 0.8 \
    --host 127.0.0.1 --port "$PORT" \
    "$@"
