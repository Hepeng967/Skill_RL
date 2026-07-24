#!/usr/bin/env bash
set -euo pipefail

# Background launcher for the unmodified HiSSD baseline.

BASELINE_ROOT="/data/hp/Skill_RL/baseline/HiSSD-main"
LOG_ROOT="/data/hp/Skill_RL/new/code/log/original-hissd"
PYTHON_BIN="/home/hp/anaconda3/envs/hissd_titan/bin/python"

TASK_CONFIG="marine-easy-expert"
DATASET_FOLDER="/data/hp/Skill_RL/new/code/dataset"
DATASET_NAME=""
GPU="0"
SEED="1"
CONFIG="hissd"
ENV_CONFIG="sc2_offline"
OFFLINE_DATA_SIZE="2000"
OFFLINE_DATA_SHUFFLE="True"
SKIP_ONLINE_TESTS="False"
BATCH_SIZE="16"
BUFFER_SIZE="16"
PYTORCH_CUDA_ALLOC_CONF_VALUE="max_split_size_mb:128"
EXTRA_ARGS=""

usage() {
  cat <<'EOF'
Usage:
  bash run_original_hissd_background.sh [options]

Options mirror run_hissd_background.sh:
  --task-config NAME
  --dataset-folder PATH
  --dataset-name NAME
  --gpu IDS
  --seed N
  --config NAME
  --env-config NAME
  --offline-data-size N
  --offline-data-shuffle B
  --batch-size N
  --buffer-size N
  --cuda-alloc-conf VALUE
  --skip-online-tests B
  --python PATH
  --extra "ARGS"
  -h, --help
EOF
}

while [[ $# -gt 0 ]]; do
  case "$1" in
    --task-config) TASK_CONFIG="$2"; shift 2 ;;
    --dataset-folder) DATASET_FOLDER="$2"; shift 2 ;;
    --dataset-name) DATASET_NAME="$2"; shift 2 ;;
    --gpu) GPU="$2"; shift 2 ;;
    --seed) SEED="$2"; shift 2 ;;
    --config) CONFIG="$2"; shift 2 ;;
    --env-config) ENV_CONFIG="$2"; shift 2 ;;
    --offline-data-size) OFFLINE_DATA_SIZE="$2"; shift 2 ;;
    --offline-data-shuffle) OFFLINE_DATA_SHUFFLE="$2"; shift 2 ;;
    --batch-size) BATCH_SIZE="$2"; shift 2 ;;
    --buffer-size) BUFFER_SIZE="$2"; shift 2 ;;
    --cuda-alloc-conf) PYTORCH_CUDA_ALLOC_CONF_VALUE="$2"; shift 2 ;;
    --skip-online-tests) SKIP_ONLINE_TESTS="$2"; shift 2 ;;
    --python) PYTHON_BIN="$2"; shift 2 ;;
    --extra) EXTRA_ARGS="$2"; shift 2 ;;
    -h|--help) usage; exit 0 ;;
    *) echo "Unknown option: $1" >&2; usage; exit 1 ;;
  esac
done

if [[ ! -x "${PYTHON_BIN}" ]]; then
  echo "Python executable not found or not executable: ${PYTHON_BIN}" >&2
  exit 1
fi

if [[ ! -d "${BASELINE_ROOT}" ]]; then
  echo "Baseline root does not exist: ${BASELINE_ROOT}" >&2
  exit 1
fi

if [[ ! -d "${DATASET_FOLDER}" ]]; then
  echo "Dataset folder does not exist: ${DATASET_FOLDER}" >&2
  exit 1
fi

BJ_TIME="$(TZ=Asia/Shanghai date +%Y%m%d_%H%M%S)"
SAFE_TASK="${TASK_CONFIG//\//_}"
LOG_DIR="${LOG_ROOT}/${SAFE_TASK}"
mkdir -p "${LOG_DIR}"
LOG_FILE="${LOG_DIR}/${BJ_TIME}.log"

CMD=(
  "${PYTHON_BIN}" "src/main.py"
  "--mto"
  "--config=${CONFIG}"
  "--env-config=${ENV_CONFIG}"
  "--task-config=${TASK_CONFIG}"
  "--seed=${SEED}"
  "--offline_data_folder=${DATASET_FOLDER}"
  "--offline_data_name=${DATASET_NAME}"
  "--offline_data_size=${OFFLINE_DATA_SIZE}"
  "--offline_data_shuffle=${OFFLINE_DATA_SHUFFLE}"
  "--debug=${SKIP_ONLINE_TESTS}"
  "--batch_size=${BATCH_SIZE}"
  "--buffer_size=${BUFFER_SIZE}"
)

EXTRA_ARG_ARRAY=()
if [[ -n "${EXTRA_ARGS}" ]]; then
  read -r -a EXTRA_ARG_ARRAY <<< "${EXTRA_ARGS}"
fi
FULL_CMD=("${CMD[@]}" "${EXTRA_ARG_ARRAY[@]}")

echo "Launching original HiSSD baseline in background"
echo "  task_config: ${TASK_CONFIG}"
echo "  gpu: ${GPU}"
echo "  seed: ${SEED}"
echo "  dataset_folder: ${DATASET_FOLDER}"
echo "  dataset_name: ${DATASET_NAME:-<auto latest>}"
echo "  skip_online_tests: ${SKIP_ONLINE_TESTS}"
echo "  batch_size: ${BATCH_SIZE}"
echo "  buffer_size: ${BUFFER_SIZE}"
echo "  log_file: ${LOG_FILE}"

{
  echo "==== Original HiSSD background run ===="
  echo "Beijing time: ${BJ_TIME}"
  echo "Baseline root: ${BASELINE_ROOT}"
  echo "Python: ${PYTHON_BIN}"
  echo "CUDA_VISIBLE_DEVICES: ${GPU}"
  echo "Task config: ${TASK_CONFIG}"
  echo "Dataset folder: ${DATASET_FOLDER}"
  echo "Dataset name: ${DATASET_NAME:-<auto latest>}"
  echo "Skip online tests: ${SKIP_ONLINE_TESTS}"
  echo "Batch size: ${BATCH_SIZE}"
  echo "Buffer size: ${BUFFER_SIZE}"
  echo "PYTORCH_CUDA_ALLOC_CONF: ${PYTORCH_CUDA_ALLOC_CONF_VALUE}"
  echo "Seed: ${SEED}"
  echo "Extra args: ${EXTRA_ARGS:-<none>}"
  echo "Command:"
  printf ' %q' CUDA_VISIBLE_DEVICES="${GPU}" "${FULL_CMD[@]}"
  echo
  echo "=============================="
} > "${LOG_FILE}"

cd "${BASELINE_ROOT}"

setsid bash -c '
  echo "Child started at: $(date "+%F %T %z")"
  env PYTHONUNBUFFERED=1 CUDA_VISIBLE_DEVICES="$1" PYTORCH_CUDA_ALLOC_CONF="$2" "${@:3}"
  rc=$?
  echo "Child exited at: $(date "+%F %T %z")"
  echo "Child exit code: ${rc}"
  exit "${rc}"
' bash "${GPU}" "${PYTORCH_CUDA_ALLOC_CONF_VALUE}" "${FULL_CMD[@]}" < /dev/null >> "${LOG_FILE}" 2>&1 &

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
echo "Watch: tail -f ${LOG_FILE}"
