#!/bin/bash
# Serve a DiffusionVL checkpoint with SGLang's block-diffusion scheduler.
#
#   bash sglang_adapter/run_server.sh <model_path> [port] [extra sglang args...]
#
# The checkpoint must be a self-contained DiffusionVL-Qwen3VL one (config.json
# with model_type diffusionvl_qwen3vl, plus tokenizer and preprocessor files).
set -euo pipefail

MODEL_PATH=${1:?usage: run_server.sh <model_path> [port] [extra args...]}
PORT=${2:-31000}
shift $(( $# >= 2 ? 2 : 1 ))

ROOT=$(cd "$(dirname "$0")/.." && pwd)
VENV=${DIFFUSIONVL_SGLANG_VENV:-/public/users/xuemaixuan/envs/sglang-venv}

# JIT compilation needs the venv's ninja even without `source activate`.
export PATH="$VENV/bin:$PATH"

export SGLANG_EXTERNAL_MODEL_PACKAGE=sglang_adapter
export SGLANG_EXTERNAL_MM_MODEL_ARCH=DiffusionVLQwen3VLForConditionalGeneration
export SGLANG_EXTERNAL_MM_PROCESSOR_PACKAGE=sglang_adapter
export PYTHONPATH="$ROOT${PYTHONPATH:+:$PYTHONPATH}"

# The per-image vision-embedding cache defaults to 100 MB; a 16k-token
# image embedding is ~133 MB, so every dLLM prefill chunk would re-run
# the vision tower (~50 min per long-image request). 4 GB holds several.
export SGLANG_VLM_CACHE_SIZE_MB=${SGLANG_VLM_CACHE_SIZE_MB:-4096}

# Default config: hybrid commit policy + block-causal canvas prefill (P1,
# PATCHES.md §6). Override with DIFFUSIONVL_DLLM_CONFIG, e.g.
#   hybrid_qwen.yaml           canvas off (A/B baseline)
#   low_confidence.yaml        original threshold-only policy
exec "$VENV/bin/python" -m sglang.launch_server \
    --model-path "$MODEL_PATH" \
    --trust-remote-code \
    --dtype bfloat16 \
    --json-model-override-args '{"architectures":["DiffusionVLQwen3VLForConditionalGeneration"]}' \
    --dllm-algorithm LowConfidence \
    --dllm-algorithm-config "${DIFFUSIONVL_DLLM_CONFIG:-$ROOT/sglang_adapter/hybrid_qwen_canvas.yaml}" \
    --attention-backend triton \
    --mm-preprocess-cache-size-mb 0 \
    --disable-decode-cuda-graph --disable-prefill-cuda-graph \
    --mem-fraction-static 0.8 \
    --host 127.0.0.1 --port "$PORT" \
    "$@"
