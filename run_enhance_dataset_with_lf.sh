#!/usr/bin/env bash
set -euo pipefail

CODE_ROOT="${CODE_ROOT:-/data/hp/Skill_RL/new/code}"
PYTHON_BIN="${PYTHON_BIN:-/home/hp/anaconda3/envs/SMAC/bin/python}"

LF_RUNS_ROOT="${LF_RUNS_ROOT:-${CODE_ROOT}/skill/Label_function_v3/runs}"
DATASET_ROOT="${DATASET_ROOT:-${CODE_ROOT}/dataset}"
OUTPUT_ROOT="${OUTPUT_ROOT:-${CODE_ROOT}/dataset_enhancement}"
LF_FILENAME="${LF_FILENAME:-label_functions_temp.py}"

# Embedding options:
# - t5: use a T5 encoder from HuggingFace transformers. Default model is t5-small.
# - hash: deterministic local hash embedding, no model dependency.
# - onehot: one-hot over skill labels plus ABSTAIN/CONFLICT.
EMBEDDING_BACKEND="${EMBEDDING_BACKEND:-t5}"
T5_MODEL="${T5_MODEL:-t5-small}"
T5_DEVICE="${T5_DEVICE:-auto}"
EMBEDDING_DIM="${EMBEDDING_DIM:-32}"

MIN_VALID_STEPS="${MIN_VALID_STEPS:-2}"
CHUNK_EPISODES="${CHUNK_EPISODES:-32}"
PROGRESS_EVERY="${PROGRESS_EVERY:-50}"
OVERWRITE="${OVERWRITE:-1}"
LIMIT_FILES="${LIMIT_FILES:-0}"
# Default behavior: launch this job in the background and write logs.
# Use BACKGROUND=0 bash run_enhance_dataset_with_lf.sh for foreground debugging.
BACKGROUND="${BACKGROUND:-1}"
_ENHANCE_BACKGROUND_CHILD="${_ENHANCE_BACKGROUND_CHILD:-0}"

RUN_TS="$(date '+%Y%m%d_%H%M%S')"
LOG_DIR="${OUTPUT_ROOT}/logs"
LOG_FILE="${LOG_DIR}/enhance_${RUN_TS}.log"
mkdir -p "${LOG_DIR}"

if [[ "${BACKGROUND}" == "1" && "${_ENHANCE_BACKGROUND_CHILD}" != "1" ]]; then
  NOHUP_LOG="${LOG_DIR}/nohup_enhance_${RUN_TS}.log"
  echo "Starting dataset enhancement in background."
  echo "Nohup log: ${NOHUP_LOG}"
  echo "Detailed log will be created under: ${LOG_DIR}/enhance_*.log"
  echo "Run in foreground with: BACKGROUND=0 bash $0"
  _ENHANCE_BACKGROUND_CHILD=1 nohup bash "$0" > "${NOHUP_LOG}" 2>&1 &
  echo "PID: $!"
  echo "Watch with: tail -f ${NOHUP_LOG}"
  exit 0
fi

echo "Log file: ${LOG_FILE}"
echo "Code root: ${CODE_ROOT}" | tee -a "${LOG_FILE}"
echo "LF runs root: ${LF_RUNS_ROOT}" | tee -a "${LOG_FILE}"
echo "Dataset root: ${DATASET_ROOT}" | tee -a "${LOG_FILE}"
echo "Output root: ${OUTPUT_ROOT}" | tee -a "${LOG_FILE}"
echo "Embedding backend: ${EMBEDDING_BACKEND}" | tee -a "${LOG_FILE}"
echo "T5 model: ${T5_MODEL}" | tee -a "${LOG_FILE}"
echo "T5 device: ${T5_DEVICE}" | tee -a "${LOG_FILE}"
echo "Progress every: ${PROGRESS_EVERY} episodes" | tee -a "${LOG_FILE}"

if [[ "${EMBEDDING_BACKEND}" == "t5" ]]; then
  echo "Checking T5 encoder availability..." | tee -a "${LOG_FILE}"
  "${PYTHON_BIN}" - <<PY 2>&1 | tee -a "${LOG_FILE}"
import torch
from transformers import AutoTokenizer, T5EncoderModel
model_name = "${T5_MODEL}"
device = "${T5_DEVICE}"
if device == "auto":
    device = "cuda" if torch.cuda.is_available() else "cpu"
print(f"Loading {model_name} on {device} ...", flush=True)
tokenizer = AutoTokenizer.from_pretrained(model_name)
model = T5EncoderModel.from_pretrained(model_name).to(device)
print(f"T5 ready: hidden_size={model.config.d_model}, tokenizer={type(tokenizer).__name__}", flush=True)
PY
fi

ARGS=(
  "${CODE_ROOT}/enhance_dataset_with_lf.py"
  --lf-runs-root "${LF_RUNS_ROOT}"
  --dataset-root "${DATASET_ROOT}"
  --output-root "${OUTPUT_ROOT}"
  --lf-filename "${LF_FILENAME}"
  --embedding-backend "${EMBEDDING_BACKEND}"
  --embedding-dim "${EMBEDDING_DIM}"
  --t5-model "${T5_MODEL}"
  --t5-device "${T5_DEVICE}"
  --min-valid-steps "${MIN_VALID_STEPS}"
  --chunk-episodes "${CHUNK_EPISODES}"
  --progress-every "${PROGRESS_EVERY}"
)

if [[ "${OVERWRITE}" == "1" ]]; then
  ARGS+=(--overwrite)
fi

if [[ "${LIMIT_FILES}" != "0" ]]; then
  ARGS+=(--limit-files "${LIMIT_FILES}")
fi

echo "Command: ${PYTHON_BIN} -u ${ARGS[*]}" | tee -a "${LOG_FILE}"
"${PYTHON_BIN}" -u "${ARGS[@]}" 2>&1 | tee -a "${LOG_FILE}"

echo "Done. Log file: ${LOG_FILE}" | tee -a "${LOG_FILE}"
