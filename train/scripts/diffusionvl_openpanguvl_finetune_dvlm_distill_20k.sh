#!/bin/bash
# First DiffusionVL-openPanguVL run: the AR2Diffusion-adapted openPangu-VL-7B
# (OpenPangu-VL-7B-AR2Diffusion) on the original 20k medical distill set
# (SLAKE+PATH_VQA+VQA_RAD+IU_XRAY). GPUs 0-3.
# 4x GPU (0,1,2,3); image paths in the JSON are absolute, IMAGE_FOLDER is a fallback.

set -euo pipefail

export OMP_NUM_THREADS=8
export NCCL_IB_DISABLE=0
export NCCL_IB_GID_INDEX=3
export NCCL_SOCKET_IFNAME=${NCCL_SOCKET_IFNAME:-eth0}
export NCCL_DEBUG=WARN
export PYTORCH_ALLOC_CONF=${PYTORCH_ALLOC_CONF:-expandable_segments:True}
# Index GPUs by PCI bus id so "4,5,6,7" means the same cards as nvidia-smi shows.
export CUDA_DEVICE_ORDER=${CUDA_DEVICE_ORDER:-PCI_BUS_ID}
export CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-0,1,2,3}
# Paths are derived from this script's location (and overridable through the
# environment) so the run does not depend on how /home/noah/workspace is mounted.
REPO_ROOT="${REPO_ROOT:-$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)}"
DATA_ROOT="${DATA_ROOT:-$(cd "${REPO_ROOT}/../../data/dvlm" && pwd)}"
export UV_CACHE_DIR=${UV_CACHE_DIR:-${REPO_ROOT}/.uv-cache}
TRAIN_ROOT="${REPO_ROOT}/train"
export TORCH_EXTENSIONS_DIR=${TORCH_EXTENSIONS_DIR:-${REPO_ROOT}/.torch-extensions}
export TORCH_HOME=${TORCH_HOME:-${REPO_ROOT}/.torch-home}

if [[ -x "${REPO_ROOT}/.venv/bin/python" ]]; then
  export PATH="${REPO_ROOT}/.venv/bin:${PATH}"
fi
export PYTHONPATH="${TRAIN_ROOT}${PYTHONPATH:+:${PYTHONPATH}}"

PRETRAINED_CHECKPOINT="${PRETRAINED_CHECKPOINT:-${DATA_ROOT}/ckpt/OpenPangu-VL-7B-AR2Diffusion}"
DATA_PATH="${DATA_PATH:-${DATA_ROOT}/dataset/dvlm_distill_qwen38_with_think_sharegpt.json}"
IMAGE_FOLDER="${IMAGE_FOLDER:-/home/noah/workspace/rocket/Dataset/dvlm_distill_qwen38}"
OUTPUT_ROOT="${OUTPUT_ROOT:-${DATA_ROOT}/outputs/diffusionvl_openpanguvl_dvlm_distill}"
# Entry point; override to wrap train() (e.g. to cap per-process GPU memory).
TRAIN_ENTRY="${TRAIN_ENTRY:-llava/train/train_mem.py}"

NUM_NODES=${1:-1}
GPU_NUM=${GPU_NUM:-${2:-4}}
RUN_NAME=${3:-"openpanguvl_distill_qwen38_20k_sft_5ep"}
BD3LM_BLOCK_SIZE=${4:-8}
NUM_EPOCHS=${5:-5}
# Global batch 32 kept identical to the reference run: 4 GPUs x per_device 4 x accum 2.
PER_DEVICE_BS=${PER_DEVICE_BS:-4}
GRAD_ACCUM=${GRAD_ACCUM:-2}
# Gradient checkpointing ON: bs=4 without it OOMs on long-sequence batches
# (~111GB activations + fragmentation on 139.8GB cards). Disable with GRAD_CKPT=False
# only if you also drop PER_DEVICE_BS to 2.
GRAD_CKPT=${GRAD_CKPT:-True}
MASTER_ADDR=${MASTER_ADDR:-"127.0.0.1"}
MASTER_PORT=${MASTER_PORT:-"29523"}
RANK=${RANK:-"0"}

RUN_DIR="${OUTPUT_ROOT}/${RUN_NAME}"
mkdir -p "${RUN_DIR}/logs/train"
TRAIN_LOG="${RUN_DIR}/logs/train/train_$(date +%Y%m%d_%H%M%S).log"

echo "=========================================="
echo "DiffusionVL-openPanguVL dvlm_distill SFT (4 GPU)"
echo "=========================================="
echo "checkpoint: ${PRETRAINED_CHECKPOINT}"
echo "data:       ${DATA_PATH}"
echo "images:     ${IMAGE_FOLDER} (JSON uses absolute paths)"
echo "output:     ${RUN_DIR}"
echo "train_log:  ${TRAIN_LOG}"
echo "gpus:       ${CUDA_VISIBLE_DEVICES} (nproc=${GPU_NUM})"
echo "epochs:     ${NUM_EPOCHS}"
echo "batch:      per_device=${PER_DEVICE_BS} accum=${GRAD_ACCUM} (global=$((GPU_NUM * PER_DEVICE_BS * GRAD_ACCUM)))"
echo "sequence:   max_length=8192, gradient_checkpointing=${GRAD_CKPT}"

# train.py auto-resumes from the last checkpoint-* in output_dir if present.
LATEST_CKPT=$(ls -d "${RUN_DIR}"/checkpoint-* 2>/dev/null | sort -V | tail -1 || true)
if [[ -n "${LATEST_CKPT}" ]]; then
  echo "resume:     ${LATEST_CKPT}"
else
  echo "resume:     (no checkpoint in output_dir, fresh start)"
fi
echo "=========================================="

cd "${TRAIN_ROOT}"

# `python -m torch.distributed.run` instead of the `torchrun` wrapper: a venv created
# under a different mount path leaves wrapper shebangs pointing at a missing interpreter.
python -m torch.distributed.run --nproc_per_node="${GPU_NUM}" --nnodes="${NUM_NODES}" \
    --master_addr="${MASTER_ADDR}" --master_port="${MASTER_PORT}" --node_rank="${RANK}" \
    "${TRAIN_ENTRY}" \
    --deepspeed "${DEEPSPEED_CFG:-scripts/zero2.json}" \
    --model_name_or_path "${PRETRAINED_CHECKPOINT}" \
    --version openpangu \
    --data_path "${DATA_PATH}" \
    --image_folder "${IMAGE_FOLDER}" \
    --mm_tunable_parts="mm_vision_tower,mm_mlp_adapter,mm_language_model" \
    --mm_vision_tower_lr 2e-6 \
    --vision_tower "${PRETRAINED_CHECKPOINT}" \
    --mm_projector_type openpangu_merger \
    --mm_vision_select_layer -2 \
    --mm_use_im_start_end False \
    --mm_use_im_patch_token False \
    --group_by_modality_length True \
    --image_aspect_ratio pad \
    --bf16 True \
    --run_name "${RUN_NAME}" \
    --output_dir "${RUN_DIR}" \
    --num_train_epochs "${NUM_EPOCHS}" \
    --max_steps "${MAX_STEPS:--1}" \
    --per_device_train_batch_size "${PER_DEVICE_BS}" \
    --per_device_eval_batch_size "${PER_DEVICE_BS}" \
    --gradient_accumulation_steps "${GRAD_ACCUM}" \
    --eval_strategy no \
    --save_strategy "${SAVE_STRATEGY:-epoch}" \
    --save_total_limit 5 \
    --learning_rate 1e-5 \
    --weight_decay 0 \
    --warmup_ratio 0.03 \
    --force_model_type diffusionvl_openpanguvl \
    --bd3lm_block_aligned_eos True \
    --lr_scheduler_type cosine \
    --logging_steps 1 \
    --tf32 True \
    --model_max_length 8192 \
    --max_pixels 1048576 \
    --gradient_checkpointing "${GRAD_CKPT}" \
    --dataloader_num_workers "${DATALOADER_WORKERS:-4}" \
    --lazy_preprocess True \
    --report_to none \
    --dataloader_drop_last True \
    --attn_implementation sdpa \
    --use_conversation_mask False \
    --enable_bd3lm True \
    --bd3lm_block_size "${BD3LM_BLOCK_SIZE}" \
    2>&1 | tee -a "${TRAIN_LOG}"
