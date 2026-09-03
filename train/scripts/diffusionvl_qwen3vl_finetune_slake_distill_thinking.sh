#!/bin/bash
# SLAKE distillation SFT from Qwen3-VL-8B-Thinking-AR2Diffusion.

set -euo pipefail

export OMP_NUM_THREADS=8
export NCCL_IB_DISABLE=0
export NCCL_IB_GID_INDEX=3
export NCCL_SOCKET_IFNAME=${NCCL_SOCKET_IFNAME:-eth0}
export NCCL_DEBUG=WARN
export CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-4,5,6,7}
export UV_CACHE_DIR=${UV_CACHE_DIR:-/home/noah/workspace/xuemaixuan/codes/DiffusionVL/.uv-cache}

REPO_ROOT="/home/noah/workspace/xuemaixuan/codes/DiffusionVL"
TRAIN_ROOT="${REPO_ROOT}/train"
export TORCH_EXTENSIONS_DIR=${TORCH_EXTENSIONS_DIR:-${REPO_ROOT}/.torch-extensions}
export TORCH_HOME=${TORCH_HOME:-${REPO_ROOT}/.torch-home}

if [[ -x "${REPO_ROOT}/.venv/bin/python" ]]; then
  export PATH="${REPO_ROOT}/.venv/bin:${PATH}"
fi
export PYTHONPATH="${TRAIN_ROOT}${PYTHONPATH:+:${PYTHONPATH}}"

PRETRAINED_CHECKPOINT="/home/noah/workspace/xuemaixuan/data/dvlm/ckpt/Qwen3-VL-8B-Thinking-AR2Diffusion"
DATA_PATH="/home/noah/workspace/rocket/Dataset/dvlm_distill_qwen38/SLAKE/train.json"
IMAGE_FOLDER="/home/noah/workspace/rocket/Dataset/dvlm_distill_qwen38"
OUTPUT_ROOT="/home/noah/workspace/xuemaixuan/data/dvlm/outputs/diffusionvl_qwen3vl_slake_distill"

NUM_NODES=${1:-1}
GPU_NUM=${2:-4}
RUN_NAME=${3:-"slake_distill_thinking_sft_5ep"}
BD3LM_BLOCK_SIZE=${4:-8}
NUM_EPOCHS=${5:-5}
MASTER_ADDR=${MASTER_ADDR:-"127.0.0.1"}
MASTER_PORT=${MASTER_PORT:-"29517"}
RANK=${RANK:-"0"}

RUN_DIR="${OUTPUT_ROOT}/${RUN_NAME}"
mkdir -p "${RUN_DIR}/logs/train"
TRAIN_LOG="${RUN_DIR}/logs/train/train_$(date +%Y%m%d_%H%M%S).log"

echo "=========================================="
echo "DiffusionVL-Qwen3VL SLAKE distillation SFT (Thinking)"
echo "=========================================="
echo "checkpoint: ${PRETRAINED_CHECKPOINT}"
echo "data:       ${DATA_PATH}"
echo "images:     ${IMAGE_FOLDER}"
echo "output:     ${RUN_DIR}"
echo "train_log:  ${TRAIN_LOG}"
echo "gpus:       ${CUDA_VISIBLE_DEVICES} (nproc=${GPU_NUM})"
echo "epochs:     ${NUM_EPOCHS}"
echo "batch:      per_device=2 accum=4 (global=32)"
echo "sequence:   max_length=8192, gradient_checkpointing=True"
echo "=========================================="

cd "${TRAIN_ROOT}"

torchrun --nproc_per_node="${GPU_NUM}" --nnodes="${NUM_NODES}" \
    --master_addr="${MASTER_ADDR}" --master_port="${MASTER_PORT}" --node_rank="${RANK}" \
    llava/train/train_mem.py \
    --deepspeed scripts/zero2.json \
    --model_name_or_path "${PRETRAINED_CHECKPOINT}" \
    --version qwen_2_5 \
    --data_path "${DATA_PATH}" \
    --image_folder "${IMAGE_FOLDER}" \
    --mm_tunable_parts="mm_vision_tower,mm_mlp_adapter,mm_language_model" \
    --mm_vision_tower_lr 2e-6 \
    --vision_tower "${PRETRAINED_CHECKPOINT}" \
    --mm_projector_type qwen3_merger \
    --mm_vision_select_layer -2 \
    --mm_use_im_start_end False \
    --mm_use_im_patch_token False \
    --group_by_modality_length True \
    --image_aspect_ratio pad \
    --bf16 True \
    --run_name "${RUN_NAME}" \
    --output_dir "${RUN_DIR}" \
    --num_train_epochs "${NUM_EPOCHS}" \
    --max_steps -1 \
    --per_device_train_batch_size 2 \
    --per_device_eval_batch_size 2 \
    --gradient_accumulation_steps 4 \
    --eval_strategy no \
    --save_strategy epoch \
    --save_total_limit 5 \
    --learning_rate 1e-5 \
    --weight_decay 0 \
    --warmup_ratio 0.03 \
    --force_model_type diffusionvl_qwen3vl \
    --bd3lm_block_aligned_eos True \
    --lr_scheduler_type cosine \
    --logging_steps 1 \
    --tf32 True \
    --model_max_length 8192 \
    --max_pixels 1048576 \
    --gradient_checkpointing True \
    --dataloader_num_workers 4 \
    --lazy_preprocess True \
    --report_to none \
    --dataloader_drop_last True \
    --attn_implementation sdpa \
    --use_conversation_mask False \
    --enable_bd3lm True \
    --bd3lm_block_size "${BD3LM_BLOCK_SIZE}" \
    2>&1 | tee -a "${TRAIN_LOG}"
