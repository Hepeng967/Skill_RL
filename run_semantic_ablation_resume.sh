#!/usr/bin/env bash
set -u

PROJECT_ROOT="/data/hp/SKILL_RL/new/code"
LAUNCHER="${PROJECT_ROOT}/run_hissd_background.sh"
QUEUE_LOG_DIR="${PROJECT_ROOT}/log/semantic_ablation_queue"
mkdir -p "${QUEUE_LOG_DIR}"
STAMP="$(TZ=Asia/Shanghai date +%Y%m%d_%H%M%S)"
QUEUE_LOG="${QUEUE_LOG_DIR}/resume_${STAMP}.log"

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

launch_one() {
  local task="$1"
  local seed="$2"
  local gpu="$3"
  local extra_args="$4"
  local tmp
  tmp="$(mktemp)"
  log "launch task=${task} seed=${seed} gpu=${gpu} extra=${extra_args}"
  bash "${LAUNCHER}" \
    --task-config "${task}" \
    --seed "${seed}" \
    --gpu "${gpu}" \
    --skip-online-tests True \
    --extra "${extra_args}" >"${tmp}" 2>&1
  local rc="$?"
  sed 's/^/  launcher: /' "${tmp}" | tee -a "${QUEUE_LOG}"
  if [[ "${rc}" != "0" ]]; then
    log "ERROR launcher rc=${rc} task=${task} seed=${seed}"
    rm -f "${tmp}"
    return "${rc}"
  fi
  local pid
  pid="$(awk -F'PID=' '/Started\. PID=/{print $2}' "${tmp}" | tail -n 1)"
  rm -f "${tmp}"
  if [[ -z "${pid}" ]]; then
    log "ERROR failed to parse PID task=${task} seed=${seed}"
    return 1
  fi
  echo "${pid}"
}

poll_pids() {
  local phase="$1"
  shift
  local pids=("$@")
  local running=1
  log "phase=${phase} polling ${#pids[@]} PIDs: ${pids[*]}"
  while [[ "${running}" != "0" ]]; do
    running=0
    for pid in "${pids[@]}"; do
      if kill -0 "${pid}" 2>/dev/null; then
        running=$((running + 1))
      fi
    done
    log "phase=${phase} still_running=${running}"
    if [[ "${running}" != "0" ]]; then
      sleep 60
    fi
  done
  log "phase=${phase} all PIDs exited"
}

log "semantic ablation resume started"
log "GPUs: ${GPUS[*]}"

phase1_pids=(2853813)
idx=1
for task in "${TASKS[@]}"; do
  for seed in "${SEEDS[@]}"; do
    if [[ "${task}" == "marine-hard-expert" && "${seed}" == "1" ]]; then
      continue
    fi
    gpu="${GPUS[$((idx % ${#GPUS[@]}))]}"
    idx=$((idx + 1))
    pid="$(launch_one "${task}" "${seed}" "${gpu}" "--remark=abl_no_skill --semantic_skill_coef=0.0")"
    phase1_pids+=("${pid}")
    sleep 2
  done
 done

poll_pids "without_semantic_skill_loss" "${phase1_pids[@]}"

phase2_pids=()
idx=0
for task in "${TASKS[@]}"; do
  for seed in "${SEEDS[@]}"; do
    gpu="${GPUS[$((idx % ${#GPUS[@]}))]}"
    idx=$((idx + 1))
    pid="$(launch_one "${task}" "${seed}" "${gpu}" "--remark=abl_no_align --semantic_align_coef=0.0")"
    phase2_pids+=("${pid}")
    sleep 2
  done
 done

poll_pids "without_semantic_align_loss" "${phase2_pids[@]}"
log "semantic ablation resume finished"
