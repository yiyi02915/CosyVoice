#!/usr/bin/env bash
set -euo pipefail

: "${TOKENIZED_DATA_DIR:?set TOKENIZED_DATA_DIR to the directory containing motion/train.jsonl}"
: "${PRETRAINED_MODEL_DIR:?set PRETRAINED_MODEL_DIR to CosyVoice2-0.5B}"

PYTHON_BIN="${PYTHON_BIN:-python}"
FEATURE_BATCH_SIZE="${FEATURE_BATCH_SIZE:-8}"
NUM_GPUS="${NUM_GPUS:-1}"
NUM_WORKERS="${NUM_WORKERS:-0}"
CHECKPOINT="${CHECKPOINT:-${PRETRAINED_MODEL_DIR}/llm.pt}"
FEATURE_DIR="${FEATURE_DIR:-${TOKENIZED_DATA_DIR}/features_block_ar}"
PREPARED_DATA_DIR="${PREPARED_DATA_DIR:-${TOKENIZED_DATA_DIR}/prepared_block_ar}"
OUTPUT_DIR="${OUTPUT_DIR:-exp/emovoice_speech_text_to_motion_block_ar}"
RECIPE_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_DIR="$(cd "${RECIPE_DIR}/../../.." && pwd)"

cd "${REPO_DIR}"
export PYTHONPATH="${REPO_DIR}${PYTHONPATH:+:${PYTHONPATH}}"

for split in train cv; do
  echo "[$(date --iso-8601=seconds)] caching HuBERT/prosody features: ${split}"
  "${PYTHON_BIN}" -m tools.extract_speech_motion_features \
    --input "${TOKENIZED_DATA_DIR}/motion/${split}.jsonl" \
    --output "${FEATURE_DIR}/${split}.jsonl" \
    --feature-dir "${FEATURE_DIR}/${split}" \
    --hubert-backend torchaudio \
    --batch-size "${FEATURE_BATCH_SIZE}" \
    --device cuda
done

echo "[$(date --iso-8601=seconds)] validating and balancing Stage 1 manifests"
"${PYTHON_BIN}" -m tools.prepare_speech_motion_stage1 \
  --train-input "${FEATURE_DIR}/train.jsonl" \
  --cv-input "${FEATURE_DIR}/cv.jsonl" \
  --motion-tokenizer-contract "${TOKENIZED_DATA_DIR}/motion/motion_tokenizer_contract.json" \
  --output-dir "${PREPARED_DATA_DIR}" \
  --max-frames 750

echo "[$(date --iso-8601=seconds)] starting block-autoregressive training"
PRETRAINED_MODEL_DIR="${PRETRAINED_MODEL_DIR}" \
PREPARED_DATA_DIR="${PREPARED_DATA_DIR}" \
CHECKPOINT="${CHECKPOINT}" \
OUTPUT_DIR="${OUTPUT_DIR}" \
PYTHON_BIN="${PYTHON_BIN}" \
NUM_GPUS="${NUM_GPUS}" \
NUM_WORKERS="${NUM_WORKERS}" \
bash "${RECIPE_DIR}/train_emovoice.sh"
