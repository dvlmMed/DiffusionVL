#!/bin/bash
# Run MedEvalKit SGLang parity evaluation for OpenPangu combined224k_ep3.
# Requires a running parity server (op8_low_confidence_parity.yaml) on :31001,
# e.g. started with --max-running-requests 16 and
# SGLANG_ENABLE_STRICT_MEM_CHECK_DURING_IDLE=0.
set -euo pipefail

OUT=${1:-/public/users/xuemaixuan/data/dvlm/outputs/diffusionvl_openpanguvl_combined224k/sglang_eval_parity_20261218}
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

run_dataset() {
    local ds=$1
    local chunks=$2
    echo "===== START $ds num_chunks=$chunks $(date '+%F %T') ====="
    curl -sf "$SGLANG_EVAL_URLS/health" >/dev/null || { echo "server not healthy"; exit 3; }
    "$PY" "$EVALKIT/.agents/skills/dvlm-parallel-eval/scripts/sglang/run_eval_sglang.py" \
        --eval_datasets "$ds" \
        --datasets_path /public/users/fuxiaojin/codes/medical_RL-main/data/raw \
        --output_path "$OUT" \
        --model_name DiffusionVL_SGLang \
        --model_path "$MODEL_HF" \
        --use_vllm False --reasoning True --seed 42 \
        --eval_batch_size 64 --max_new_tokens 1024 \
        --temperature 0 --top_p 1.0 --max_image_num 8 \
        --num_chunks "$chunks" --chunk_idx 0 \
        --diffusion_steps 8 --remasking_strategy low_confidence_static \
        --diffusion_min_pixels 147456 --diffusion_max_pixels 1048576 \
        --use_llm_judge False
    echo "===== DONE $ds $(date '+%F %T') ====="
}

run_dataset SLAKE 1
run_dataset VQA_RAD 1
run_dataset PATH_VQA 32
run_dataset PMC_VQA 160

echo "===== ALL_DONE $(date '+%F %T') ====="
