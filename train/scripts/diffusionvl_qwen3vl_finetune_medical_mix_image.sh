#!/bin/bash
# Medical Mix image-only ShareGPT SFT for DiffusionVL-Qwen3VL
# Checkpoint: global_step_154 converted DiffusionVL weights
# Data: medical_mix_20k score=1 image ShareGPT
# GPUs: 0,1,2,3 | Epochs: 2 (override with 5th arg)

set -euo pipefail

export OMP_NUM_THREADS=8
export NCCL_IB_DISABLE=0
export NCCL_IB_GID_INDEX=3
export NCCL_SOCKET_IFNAME=${NCCL_SOCKET_IFNAME:-eth0}
export NCCL_DEBUG=WARN
export CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-0,1,2,3}
export UV_CACHE_DIR=${UV_CACHE_DIR:-/home/noah/workspace/xuemaixuan/codes/DiffusionVL/.uv-cache}

REPO_ROOT="/home/noah/workspace/xuemaixuan/codes/DiffusionVL"
TRAIN_ROOT="${REPO_ROOT}/train"
# HOME on this box is not writable for torch JIT extensions (FusedAdam).
export TORCH_EXTENSIONS_DIR=${TORCH_EXTENSIONS_DIR:-${REPO_ROOT}/.torch-extensions}
export TORCH_HOME=${TORCH_HOME:-${REPO_ROOT}/.torch-home}
cd "${TRAIN_ROOT}"

# Prefer project venv
if [[ -x "${REPO_ROOT}/.venv/bin/python" ]]; then
  export PATH="${REPO_ROOT}/.venv/bin:${PATH}"
fi
export PYTHONPATH="${TRAIN_ROOT}${PYTHONPATH:+:${PYTHONPATH}}"

PRETRAINED_CHECKPOINT="/home/noah/workspace/xuemaixuan/data/dvlm/ckpt/qwen3vl_global_step_154_diffusionvl"
DATA_PATH="/home/noah/workspace/xuemaixuan/data/dvlm/dataset/medical_mix_20k_score1_sharegpt_image.json"
# Image paths in the json are absolute; folder is unused when paths are abs.
IMAGE_FOLDER="/"
OUTPUT_DIR="/home/noah/workspace/xuemaixuan/data/dvlm/outputs/diffusionvl_qwen3vl_medical_mix_image"

num_node=${1:-1}
gpu_num=${2:-4}
custom_run_name=${3:-"medical_mix_image_sft_2ep"}
BD3LM_BLOCK_SIZE=${4:-8}
NUM_EPOCHS=${5:-2}

MASTER_ADDR=${MASTER_ADDR:-"127.0.0.1"}
MASTER_PORT=${MASTER_PORT:-"29511"}
RANK=${RANK:-"0"}

RUN_DIR="${OUTPUT_DIR}/${custom_run_name}"
mkdir -p "${RUN_DIR}/logs/train" "${RUN_DIR}/logs/infer" "${RUN_DIR}/infer" "${RUN_DIR}/plots"
TRAIN_LOG="${RUN_DIR}/logs/train/train_$(date +%Y%m%d_%H%M%S).log"

echo "=========================================="
echo "DiffusionVL-Qwen3VL Medical Mix Image SFT"
echo "=========================================="
echo "checkpoint: ${PRETRAINED_CHECKPOINT}"
echo "data:       ${DATA_PATH}"
echo "output:     ${RUN_DIR}"
echo "train_log:  ${TRAIN_LOG}"
echo "gpus:       ${CUDA_VISIBLE_DEVICES} (nproc=${gpu_num})"
echo "epochs:     ${NUM_EPOCHS}"
echo "deepspeed:  zero2 | checkpointing: off | max_pixels: 1048576"
echo "batch:      per_device=4 accum=2  (global=32)"
echo "epoch_fit:  100 train samples, gen_length=512, steps=8 -> <run>/infer/"
echo "python:     $(which python)"
echo "=========================================="

LLM_VERSION=${PRETRAINED_CHECKPOINT}
VISION_MODEL_VERSION=${PRETRAINED_CHECKPOINT}
PROMPT_VERSION=qwen_2_5
BASE_RUN_NAME=${custom_run_name}

torchrun --nproc_per_node="${gpu_num}" --nnodes="${num_node}" \
    --master_addr="${MASTER_ADDR}" --master_port="${MASTER_PORT}" --node_rank="${RANK}" \
    llava/train/train_mem.py \
    --deepspeed scripts/zero2.json \
    --model_name_or_path "${LLM_VERSION}" \
    --version "${PROMPT_VERSION}" \
    --data_path "${DATA_PATH}" \
    --image_folder "${IMAGE_FOLDER}" \
    --mm_tunable_parts="mm_vision_tower,mm_mlp_adapter,mm_language_model" \
    --mm_vision_tower_lr=2e-6 \
    --vision_tower "${VISION_MODEL_VERSION}" \
    --mm_projector_type qwen3_merger \
    --mm_vision_select_layer -2 \
    --mm_use_im_start_end False \
    --mm_use_im_patch_token False \
    --group_by_modality_length True \
    --image_aspect_ratio pad \
    --bf16 True \
    --run_name "${BASE_RUN_NAME}" \
    --output_dir "${RUN_DIR}" \
    --num_train_epochs "${NUM_EPOCHS}" \
    --max_steps -1 \
    --per_device_train_batch_size 4 \
    --per_device_eval_batch_size 4 \
    --gradient_accumulation_steps 2 \
    --eval_strategy "no" \
    --save_strategy "epoch" \
    --save_steps 200 \
    --save_total_limit 8 \
    --epoch_fit_infer True \
    --epoch_fit_data_path "${DATA_PATH}" \
    --epoch_fit_num_samples 100 \
    --epoch_fit_gen_length 512 \
    --epoch_fit_steps 8 \
    --learning_rate 1e-5 \
    --weight_decay 0. \
    --warmup_ratio 0.03 \
    --force_model_type "diffusionvl_qwen3vl" \
    --bd3lm_block_aligned_eos True \
    --lr_scheduler_type "cosine" \
    --logging_steps 1 \
    --tf32 True \
    --model_max_length 8192 \
    --max_pixels 1048576 \
    --gradient_checkpointing False \
    --dataloader_num_workers 4 \
    --lazy_preprocess True \
    --report_to none \
    --dataloader_drop_last True \
    --attn_implementation sdpa \
    --use_conversation_mask False \
    --enable_bd3lm True \
    --bd3lm_block_size "${BD3LM_BLOCK_SIZE}" \
    2>&1 | tee -a "${TRAIN_LOG}"
