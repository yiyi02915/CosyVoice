#!/usr/bin/env bash
set -euo pipefail

: "${DATASET_ROOT:?set DATASET_ROOT to the EmoVoice-Face root}"
: "${PRETRAINED_MODEL_DIR:?set PRETRAINED_MODEL_DIR to CosyVoice2-0.5B}"
: "${TOKENIZER_SOURCE:?set TOKENIZER_SOURCE to Face_Tokenizer-main}"
: "${TOKENIZER_CONFIG:?set TOKENIZER_CONFIG to arkit_61d_causal_fsq.yaml}"
: "${TOKENIZER_CHECKPOINT:?set TOKENIZER_CHECKPOINT to the frozen best.pt}"

RECIPE_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_DIR="$(cd "${RECIPE_DIR}/../../.." && pwd)"
WORK_DIR="${WORK_DIR:-${REPO_DIR}/data/emovoice_stage1}"
NUM_THREADS="${NUM_THREADS:-8}"
HUBERT_MODEL="${HUBERT_MODEL:-facebook/hubert-base-ls960}"
HUBERT_BACKEND="${HUBERT_BACKEND:-torchaudio}"
FEATURE_BATCH_SIZE="${FEATURE_BATCH_SIZE:-8}"
PYTHON_BIN="${PYTHON_BIN:-python}"
EXTRA_PYTHONPATH="${EXTRA_PYTHONPATH:-}"

mkdir -p "${WORK_DIR}"
cd "${REPO_DIR}"
export PYTHONPATH="${EXTRA_PYTHONPATH:+${EXTRA_PYTHONPATH}:}${REPO_DIR}${PYTHONPATH:+:${PYTHONPATH}}"

"${PYTHON_BIN}" -m tools.prepare_emovoice_speech_motion_manifest \
  --dataset-root "${DATASET_ROOT}" \
  --output-dir "${WORK_DIR}/source" \
  --cv-ratio 0.05 \
  --seed 1986

for split in train cv; do
  "${PYTHON_BIN}" -m tools.tokenize_speech_motion_audio \
    --onnx-path "${PRETRAINED_MODEL_DIR}/speech_tokenizer_v2.onnx" \
    --qwen-token-path "${PRETRAINED_MODEL_DIR}/CosyVoice-BlankEN" \
    --input "${WORK_DIR}/source/${split}.jsonl" \
    --output "${WORK_DIR}/speech/${split}.jsonl" \
    --token-dir "${WORK_DIR}/speech_tokens/${split}" \
    --provider cpu \
    --num-threads "${NUM_THREADS}"
done

for split in train cv; do
  "${PYTHON_BIN}" -m tools.tokenize_emovoice_causal_fsq \
    --input "${WORK_DIR}/speech/${split}.jsonl" \
    --output "${WORK_DIR}/motion/${split}.jsonl" \
    --token-dir "${WORK_DIR}/motion_tokens/${split}" \
    --tokenizer-source "${TOKENIZER_SOURCE}" \
    --config "${TOKENIZER_CONFIG}" \
    --checkpoint "${TOKENIZER_CHECKPOINT}" \
    --input-dim 61 \
    --device cuda
done

for split in train cv; do
  "${PYTHON_BIN}" -m tools.extract_speech_motion_features \
    --input "${WORK_DIR}/motion/${split}.jsonl" \
    --output "${WORK_DIR}/features/${split}.jsonl" \
    --feature-dir "${WORK_DIR}/features/${split}" \
    --hubert-backend "${HUBERT_BACKEND}" \
    --hubert-model "${HUBERT_MODEL}" \
    --batch-size "${FEATURE_BATCH_SIZE}" \
    --device cuda
done

"${PYTHON_BIN}" -m tools.prepare_speech_motion_stage1 \
  --train-input "${WORK_DIR}/features/train.jsonl" \
  --cv-input "${WORK_DIR}/features/cv.jsonl" \
  --motion-tokenizer-contract "${WORK_DIR}/motion/motion_tokenizer_contract.json" \
  --output-dir "${WORK_DIR}/prepared" \
  --max-frames 750

echo "Prepared Stage 1 data: ${WORK_DIR}/prepared"
