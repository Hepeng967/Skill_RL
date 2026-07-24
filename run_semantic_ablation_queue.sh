#!/usr/bin/env bash
set -euo pipefail

PROJECT_ROOT="/data/hp/SKILL_RL/new/code"
LAUNCHER="${PROJECT_ROOT}/run_hissd_background.sh"
QUEUE_LOG_DIR="${PROJECT_ROOT}/log/semantic_ablation_queue"
mkdir -p "${QUEUE_LOG_DIR}"

STAMP="$(TZ=Asia/Shanghai date +%Y%m%d_%H%M%S)"
QUEUE_LOG="${QUEUE_LOG_DIR}/${STAMP}.log"

TASKS=(
  "marine-hard-expert"
  "marine-hard-medium"
  "marine-hard-medium-replay"
  "marine-hard-medium-expert"
)
SEEDS=(1 2 3)
GPUS=(1 2 3 4 6 7)

log() {
  echo "[$(date '+%F %T %z')] $*" | tee -a "${QUEUE_LOG}"
}

launch_phase() {
  local phase_name="$1"
  local extra_args="$2"
  local -a pids=()
  local idx=0

  log "==== launch phase: ${phase_name} ===="
  for task in "${TASKS[@]}"; do
    for seed in "${SEEDS[@]}"; do
      local gpu="${GPUS[$((idx % ${#GPUS[@]}))]}"
      idx=$((idx + 1))
      log "launch task=${task} seed=${seed} gpu=${gpu} extra=${extra_args}"
      local output
      output="$(
        bash "${LAUNCHER}" \
          --task-config "${task}" \
          --seed "${seed}" \
          --gpu "${gpu}" \
          --skip-online-tests True \
          --extra "${extra_args}" 2>&1
      )"
      echo "${output}" | sed 's/^/  launcher: /' | tee -a "${QUEUE_LOG}"
      local pid
      pid="$(echo "${output}" | awk -F'PID=' '/Started\\. PID=/{print $2}' | tail -n 1)"
      if [[ -z "${pid}" ]]; then
        log "ERROR: failed to parse PID for task=${task} seed=${seed}"
        exit 1
      fi
      pids+=("${pid}")
      sleep 2
    done
  done

  log "phase ${phase_name} launched ${#pids[@]} processes; polling"
  local running=1
  while [[ "${running}" != "0" ]]; do
    running=0
    for pid in "${pids[@]}"; do
      if kill -0 "${pid}" 2>/dev/null; then
        running=$((running + 1))
      fi
    done
    log "phase=${phase_name} still_running=${running}"
    if [[ "${running}" != "0" ]]; then
      sleep 60
    fi
  done
  log "phase ${phase_name} all launcher PIDs exited"
}

log "semantic ablation queue started"
log "GPUs: ${GPUS[*]}"
launch_phase "without_semantic_skill_loss" "--remark=abl_no_skill --semantic_skill_coef=0.0"
launch_phase "without_semantic_align_loss" "--remark=abl_no_align --semantic_align_coef=0.0"
log "semantic ablation queue finished"
