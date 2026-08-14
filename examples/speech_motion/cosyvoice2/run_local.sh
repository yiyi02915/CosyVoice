#!/usr/bin/env bash
set -euo pipefail

: "${PRETRAINED_MODEL_DIR:?set PRETRAINED_MODEL_DIR}"
: "${PREPARED_DATA_DIR:?set PREPARED_DATA_DIR}"

NUM_GPUS="${NUM_GPUS:-1}"
NUM_WORKERS="${NUM_WORKERS:-0}"
OUTPUT_DIR="${OUTPUT_DIR:-exp/speech_motion_stage1}"
CHECKPOINT="${CHECKPOINT:-${PRETRAINED_MODEL_DIR}/llm.pt}"
RECIPE_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_DIR="$(cd "${RECIPE_DIR}/../../.." && pwd)"
CONFIG="${RECIPE_DIR}/conf/stage1.yaml"
CONTRACT="${PREPARED_DATA_DIR}/motion_tokenizer_contract.json"

cd "${REPO_DIR}"
export PYTHONPATH="${REPO_DIR}${PYTHONPATH:+:${PYTHONPATH}}"
python -m torch.distributed.run \
  --standalone \
  --nnodes=1 \
  --nproc_per_node="${NUM_GPUS}" \
  --module cosyvoice.bin.train \
  --train_engine torch_ddp \
  --config "${CONFIG}" \
  --train_data "${PREPARED_DATA_DIR}/train.list" \
  --cv_data "${PREPARED_DATA_DIR}/cv.list" \
  --qwen_pretrain_path "${PRETRAINED_MODEL_DIR}/CosyVoice-BlankEN" \
  --motion_tokenizer_contract "${CONTRACT}" \
  --token_stats_path "${PREPARED_DATA_DIR}/token_stats.json" \
  --model llm \
  --checkpoint "${CHECKPOINT}" \
  --reset_training_state \
  --model_dir "${OUTPUT_DIR}" \
  --tensorboard_dir "${OUTPUT_DIR}/tensorboard" \
  --ddp.dist_backend nccl \
  --num_workers "${NUM_WORKERS}" \
  --pin_memory \
  --use_amp
