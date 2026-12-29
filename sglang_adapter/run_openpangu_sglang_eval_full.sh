#!/bin/bash
# Full MedEvalKit SGLang parity evaluation for PATH_VQA and PMC_VQA (OpenPangu combined224k_ep3).
# Chunked for periodic checkpoint files and resume; requires a server on :31001
# (e.g. op8_low_confidence_parity.yaml or op8_threshold_canvas.yaml; --max-running-requests 32,
#  SGLANG_ENABLE_STRICT_MEM_CHECK_DURING_IDLE=0; run with SGLANG_EVAL_CONCURRENCY=32).
set -euo pipefail

OUT=${1:-/public/users/xuemaixuan/data/dvlm/outputs/diffusionvl_openpanguvl_combined224k/sglang_eval_parity_20261218_full}
EVALKIT=/public/users/xuemaixuan/codes/MedEvalKit_v2
PY=/public/users/xuemaixuan/codes/DiffusionVL/.venv/bin/python
MODEL_HF=/public/users/xuemaixuan/data/dvlm/outputs/diffusionvl_openpanguvl_combined224k/train_out/openpanguvl_combined224k_ep3

export PYTHONPATH="$EVALKIT/.agents/skills/dvlm-parallel-eval/vendor_py:$EVALKIT"
export SGLANG_EVAL_URLS=${SGLANG_EVAL_URLS:-http://127.0.0.1:31001}
export SGLANG_EVAL_CONCURRENCY=${SGLANG_EVAL_CONCURRENCY:-16}
export SGLANG_EVAL_TIMEOUT=${SGLANG_EVAL_TIMEOUT:-1800}
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 NUMEXPR_NUM_THREADS=2
export TOKENIZERS_PARALLELISM=false HF_HUB_OFFLINE=1 REASONING=True use_llm_judge=False

mkdir -p "$OUT"

run_eval() {
    local ds=$1
    local chunks=$2
    local idx=$3
    shift 3
    "$PY" "$EVALKIT/.agents/skills/dvlm-parallel-eval/scripts/sglang/run_eval_sglang.py" \
        --eval_datasets "$ds" \
        --datasets_path /public/users/fuxiaojin/codes/medical_RL-main/data/raw \
        --output_path "$OUT" \
        --model_name DiffusionVL_SGLang \
        --model_path "$MODEL_HF" \
        --use_vllm False --reasoning True --seed 42 \
        --eval_batch_size 64 --max_new_tokens 1024 \
        --temperature 0 --top_p 1.0 --max_image_num 8 \
        --num_chunks "$chunks" --chunk_idx "$idx" \
        --diffusion_steps 8 --remasking_strategy low_confidence_static \
        --diffusion_min_pixels 147456 --diffusion_max_pixels 1048576 \
        --use_llm_judge False "$@"
}

run_dataset() {
    local ds=$1
    local chunks=$2
    mkdir -p "$OUT/$ds"
    for ((i=0; i<chunks; i++)); do
        if [ -f "$OUT/$ds/results_${i}.json" ]; then
            echo "===== SKIP $ds chunk $i/$chunks (exists) $(date '+%F %T') ====="
            continue
        fi
        echo "===== START $ds chunk $i/$chunks $(date '+%F %T') ====="
        curl -sf "$SGLANG_EVAL_URLS/health" >/dev/null || { echo "server not healthy"; exit 3; }
        run_eval "$ds" "$chunks" "$i"
        echo "===== DONE $ds chunk $i/$chunks $(date '+%F %T') ====="
    done
    if [ ! -f "$OUT/$ds/results.json" ]; then
        echo "===== AGGREGATE_CHUNKS $ds $(date '+%F %T') ====="
        curl -sf "$SGLANG_EVAL_URLS/health" >/dev/null || { echo "server not healthy"; exit 3; }
        run_eval "$ds" "$chunks" 0 --reuse_existing_results True
        echo "===== DONE AGGREGATE_CHUNKS $ds $(date '+%F %T') ====="
    fi
    echo "===== SCORE $ds $(date '+%F %T') ====="
    run_eval "$ds" 1 0 --reuse_existing_results True
    echo "===== DONE $ds $(date '+%F %T') ====="
}

run_dataset PATH_VQA 8
run_dataset PMC_VQA 16

echo "===== ALL_DONE $(date '+%F %T') ====="
