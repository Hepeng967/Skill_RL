#!/usr/bin/env bash
set -euo pipefail

PROJECT_ROOT="/data/hp/SKILL_RL/new/code"
PYTHON_BIN="/home/hp/anaconda3/envs/SMAC/bin/python"
LF_RUNS_ROOT="${PROJECT_ROOT}/skill/Label_function_v3/selected_runs_20260618_v3_latest"
DATASET_ROOT="${PROJECT_ROOT}/dataset"
OUTPUT_ROOT="${PROJECT_ROOT}/dataset_enhancement"
LOG_DIR="${OUTPUT_ROOT}/logs"
RUN_TS="$(date '+%Y%m%d_%H%M%S')"
LOG_FILE="${LOG_DIR}/enhance_selected_v3_${RUN_TS}.log"

mkdir -p "${LOG_DIR}"

CMD=(
  "${PYTHON_BIN}" "-u" "${PROJECT_ROOT}/enhance_dataset_with_lf.py"
  "--lf-runs-root" "${LF_RUNS_ROOT}"
  "--dataset-root" "${DATASET_ROOT}"
  "--output-root" "${OUTPUT_ROOT}"
  "--lf-filename" "label_functions_temp.py"
  "--embedding-backend" "hash"
  "--embedding-dim" "512"
  "--min-valid-steps" "2"
  "--chunk-episodes" "32"
  "--progress-every" "100"
  "--overwrite"
)

{
  echo "==== selected V3 LF dataset enhancement ===="
  echo "Project root: ${PROJECT_ROOT}"
  echo "Python: ${PYTHON_BIN}"
  echo "LF runs root: ${LF_RUNS_ROOT}"
  echo "Dataset root: ${DATASET_ROOT}"
  echo "Output root: ${OUTPUT_ROOT}"
  echo "Embedding: hash dim=512"
  echo "Command:"
  printf ' %q' "${CMD[@]}"
  echo
  echo "==========================================="
} > "${LOG_FILE}"

cd "${PROJECT_ROOT}"
setsid bash -c '
  echo "Child started at: $(date "+%F %T %z")"
  "$@"
  rc=$?
  echo "Child exited at: $(date "+%F %T %z")"
  echo "Child exit code: ${rc}"
  exit "${rc}"
' bash "${CMD[@]}" < /dev/null >> "${LOG_FILE}" 2>&1 &

PID="$!"
echo "PID: ${PID}" >> "${LOG_FILE}"
sleep 1
if kill -0 "${PID}" 2>/dev/null; then
  echo "Launch check: process is running after 1 second." >> "${LOG_FILE}"
else
  echo "Launch check: process exited within 1 second; see log above for error." >> "${LOG_FILE}"
fi

echo "Started. PID=${PID}"
echo "Log: ${LOG_FILE}"
