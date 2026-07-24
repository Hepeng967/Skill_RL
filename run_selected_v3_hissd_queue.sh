#!/usr/bin/env bash
set -euo pipefail

PROJECT_ROOT="/data/hp/SKILL_RL/new/code"
LAUNCHER="${PROJECT_ROOT}/run_hissd_background.sh"
PYTHON_BIN="/home/hp/anaconda3/envs/SMAC/bin/python"
MASTER_LOG_DIR="${PROJECT_ROOT}/log/selected_v3_queue"
MASTER_LOG="${MASTER_LOG_DIR}/queue_$(date '+%Y%m%d_%H%M%S').log"

mkdir -p "${MASTER_LOG_DIR}"

run_one() {
  local gpu="$1"
  local task="$2"
  local seed="$3"
  local dataset_folder="${PROJECT_ROOT}/dataset_enhancement/${task}"

  if [[ ! -d "${dataset_folder}" ]]; then
    echo "[ERROR] Missing dataset folder for ${task}: ${dataset_folder}" | tee -a "${MASTER_LOG}"
    return 1
  fi

  echo "[START] task=${task} seed=${seed} gpu=${gpu} dataset=${dataset_folder}" | tee -a "${MASTER_LOG}"
  local output
  output="$(
    bash "${LAUNCHER}" \
      --task-config "${task}" \
      --dataset-folder "${dataset_folder}" \
      --gpu "${gpu}" \
      --seed "${seed}" \
      --python "${PYTHON_BIN}" \
      --skip-online-tests False
  )"
  echo "${output}" | tee -a "${MASTER_LOG}"

  local pid
  pid="$(printf '%s\n' "${output}" | sed -n 's/^Started\. PID=\([0-9][0-9]*\).*/\1/p' | tail -1)"
  local log_file
  log_file="$(printf '%s\n' "${output}" | sed -n 's/^Log: \(.*\)$/\1/p' | tail -1)"

  if [[ -z "${pid}" ]]; then
    echo "[ERROR] Could not parse PID for task=${task} seed=${seed}" | tee -a "${MASTER_LOG}"
    return 1
  fi

  echo "[WAIT] task=${task} seed=${seed} pid=${pid} log=${log_file}" | tee -a "${MASTER_LOG}"
  while kill -0 "${pid}" 2>/dev/null; do
    sleep 60
  done

  if [[ -n "${log_file}" && -f "${log_file}" ]]; then
    local exit_line
    exit_line="$(grep -E 'Child exit code:' "${log_file}" | tail -1 || true)"
    echo "[DONE] task=${task} seed=${seed} pid=${pid} ${exit_line}" | tee -a "${MASTER_LOG}"
  else
    echo "[DONE] task=${task} seed=${seed} pid=${pid} log_missing=${log_file}" | tee -a "${MASTER_LOG}"
  fi
}

worker() {
  local gpu="$1"
  local task="$2"
  run_one "${gpu}" "${task}" 1
  run_one "${gpu}" "${task}" 2
}

echo "==== selected V3 HISSD experiment queue ====" | tee "${MASTER_LOG}"
echo "Project root: ${PROJECT_ROOT}" | tee -a "${MASTER_LOG}"
echo "Python: ${PYTHON_BIN}" | tee -a "${MASTER_LOG}"
echo "Tasks: marine-hard-medium-expert, stalker-zealot-medium, stalker-zealot-expert, stalker-zealot-medium-expert, stalker-zealot-medium-replay" | tee -a "${MASTER_LOG}"
echo "Seeds: 1, 2" | tee -a "${MASTER_LOG}"
echo "GPUs: 0-4 (within allowed 0-5)" | tee -a "${MASTER_LOG}"

worker 0 marine-hard-medium-expert &
worker 1 stalker-zealot-medium &
worker 2 stalker-zealot-expert &
worker 3 stalker-zealot-medium-expert &
worker 4 stalker-zealot-medium-replay &

wait
echo "==== queue complete ====" | tee -a "${MASTER_LOG}"
