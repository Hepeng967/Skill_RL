#!/usr/bin/env bash
set -euo pipefail

# Batch launcher for Label_function_v3.
#
# Common usage:
#   bash bash_batch_run.sh                 # run DEFAULT_TASKS in background
#   bash bash_batch_run.sh list            # show all available task configs
#   bash bash_batch_run.sh status          # show background jobs launched here
#   bash bash_batch_run.sh marine-easy-medium marine-hard-medium-replay
#   bash bash_batch_run.sh all             # run every yaml in src/config/tasks
#
# You can customize the default batch by editing DEFAULT_TASKS below. Use task
# names without ".yaml"; they must exist in TASK_CONFIG_DIR.

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
CODE_ROOT="/data/hp/SKILL_RL/new/code"
TASK_CONFIG_DIR="${CODE_ROOT}/src/config/tasks"
RUN_ONE_SCRIPT="${SCRIPT_DIR}/bash_run_v3.sh"
BATCH_LOG_DIR="${SCRIPT_DIR}/batch_logs"

# Default set: the 5 marine jobs started this afternoon.
DEFAULT_TASKS=(
  "marine-easy-expert"
  "marine-easy-medium"
  "marine-easy-medium-replay"
  "marine-hard-expert"
  "marine-hard-medium"
  "marine-hard-medium-replay"
)

# These variables are passed through to bash_run_v3.sh. Override them at launch:
#   EPISODES_PER_MAP=50 MAX_CHECKPOINTS=5 bash bash_batch_run.sh toy
SKILL_SET="${SKILL_SET:-marine_skills_5}"
EPISODES_PER_MAP="${EPISODES_PER_MAP:-100}"
SEGMENT_LEN="${SEGMENT_LEN:-5}"
SEED="${SEED:-1}"
MAX_CHECKPOINTS="${MAX_CHECKPOINTS:-10}"
PROGRESS_EVERY="${PROGRESS_EVERY:-10}"
DRY_RUN_LLM="${DRY_RUN_LLM:-0}"
SKIP_INITIAL_LLM="${SKIP_INITIAL_LLM:-0}"
FAILURE_REVISION_EVERY="${FAILURE_REVISION_EVERY:-20}"
FAILURE_CASE_WINDOW="${FAILURE_CASE_WINDOW:-6}"
REPLAY_CASE_WINDOW="${REPLAY_CASE_WINDOW:-8}"
REVISION_EVAL_WINDOW="${REVISION_EVAL_WINDOW:-80}"
MIN_COUNTEREXAMPLE_SINGLE_RATE="${MIN_COUNTEREXAMPLE_SINGLE_RATE:-1.0}"
MIN_REPLAY_SINGLE_PRESERVATION="${MIN_REPLAY_SINGLE_PRESERVATION:-1.0}"
SKILL_ADD_REVIEW_EVERY="${SKILL_ADD_REVIEW_EVERY:-30}"
SKILL_ADD_CASE_WINDOW="${SKILL_ADD_CASE_WINDOW:-0}"
MAX_SKILL_ADD_REVIEWS="${MAX_SKILL_ADD_REVIEWS:--1}"
MAX_NEW_SKILLS_PER_REVIEW="${MAX_NEW_SKILLS_PER_REVIEW:-1}"

usage() {
  cat <<EOF
Usage:
  bash $0 [task_name ...]
  bash $0 all
  bash $0 list
  bash $0 status
  bash $0 stop <task_name|all>

Examples:
  bash $0
  bash $0 marine-easy-medium marine-hard-medium-replay
  SKIP_INITIAL_LLM=1 FAILURE_REVISION_EVERY=100 bash $0 toy

Logs:
  Batch logs: ${BATCH_LOG_DIR}
  Run outputs: ${SCRIPT_DIR}/runs/<timestamp>_<task>_<skill_set>_v3/
EOF
}

available_tasks() {
  find "${TASK_CONFIG_DIR}" -maxdepth 1 -type f -name "*.yaml" -printf "%f\n" \
    | sed 's/\.yaml$//' \
    | sort
}

task_config_path() {
  local task_name="$1"
  echo "${TASK_CONFIG_DIR}/${task_name}.yaml"
}

pid_file_for() {
  local task_name="$1"
  echo "${BATCH_LOG_DIR}/${task_name}.pid"
}

log_file_for() {
  local task_name="$1"
  local stamp="$2"
  echo "${BATCH_LOG_DIR}/${stamp}_${task_name}.batch.log"
}

is_running_pid() {
  local pid="$1"
  [[ -n "${pid}" ]] && kill -0 "${pid}" >/dev/null 2>&1
}

require_task_config() {
  local task_name="$1"
  local config_path
  config_path="$(task_config_path "${task_name}")"
  if [[ ! -f "${config_path}" ]]; then
    echo "[ERROR] Unknown task: ${task_name}" >&2
    echo "Run 'bash $0 list' to see valid task names." >&2
    exit 1
  fi
}

run_one_foreground() {
  local task_name="$1"
  local config_path
  config_path="$(task_config_path "${task_name}")"

  export TASK_CONFIG="${config_path}"
  export SKILL_SET EPISODES_PER_MAP SEGMENT_LEN SEED MAX_CHECKPOINTS PROGRESS_EVERY
  export DRY_RUN_LLM SKIP_INITIAL_LLM
  export FAILURE_REVISION_EVERY FAILURE_CASE_WINDOW REPLAY_CASE_WINDOW REVISION_EVAL_WINDOW
  export MIN_COUNTEREXAMPLE_SINGLE_RATE MIN_REPLAY_SINGLE_PRESERVATION
  export SKILL_ADD_REVIEW_EVERY SKILL_ADD_CASE_WINDOW MAX_SKILL_ADD_REVIEWS MAX_NEW_SKILLS_PER_REVIEW

  exec bash "${RUN_ONE_SCRIPT}"
}

launch_one_background() {
  local task_name="$1"
  local pid_file existing_pid stamp log_file

  require_task_config "${task_name}"
  mkdir -p "${BATCH_LOG_DIR}"

  pid_file="$(pid_file_for "${task_name}")"
  if [[ -f "${pid_file}" ]]; then
    existing_pid="$(cat "${pid_file}")"
    if is_running_pid "${existing_pid}"; then
      echo "[SKIP] ${task_name} is already running with pid ${existing_pid}"
      return 0
    fi
  fi

  stamp="$(TZ=Asia/Shanghai date '+%Y-%m-%d_%H-%M-%S')"
  log_file="$(log_file_for "${task_name}" "${stamp}")"

  nohup bash "$0" __run_one "${task_name}" > "${log_file}" 2>&1 < /dev/null &
  local pid="$!"
  echo "${pid}" > "${pid_file}"
  echo "${log_file}" > "${BATCH_LOG_DIR}/${task_name}.latest_log"

  echo "[START] ${task_name}"
  echo "        pid: ${pid}"
  echo "        log: ${log_file}"
}

show_status() {
  mkdir -p "${BATCH_LOG_DIR}"
  local any=0

  for pid_file in "${BATCH_LOG_DIR}"/*.pid; do
    [[ -e "${pid_file}" ]] || continue
    any=1

    local task_name pid latest_log state
    task_name="$(basename "${pid_file}" .pid)"
    pid="$(cat "${pid_file}")"
    latest_log=""
    if [[ -f "${BATCH_LOG_DIR}/${task_name}.latest_log" ]]; then
      latest_log="$(cat "${BATCH_LOG_DIR}/${task_name}.latest_log")"
    fi
    if is_running_pid "${pid}"; then
      state="RUNNING"
    else
      state="STOPPED"
    fi
    printf "%-32s %-8s pid=%-8s log=%s\n" "${task_name}" "${state}" "${pid}" "${latest_log}"
  done

  if [[ "${any}" == "0" ]]; then
    echo "No batch jobs recorded in ${BATCH_LOG_DIR}."
  fi
}

stop_one() {
  local task_name="$1"
  local pid_file pid

  pid_file="$(pid_file_for "${task_name}")"
  if [[ ! -f "${pid_file}" ]]; then
    echo "[SKIP] no pid file for ${task_name}"
    return 0
  fi

  pid="$(cat "${pid_file}")"
  if is_running_pid "${pid}"; then
    kill "${pid}"
    echo "[STOP] ${task_name} pid ${pid}"
  else
    echo "[SKIP] ${task_name} is not running"
  fi
}

main() {
  local command="${1:-}"

  case "${command}" in
    "" )
      for task_name in "${DEFAULT_TASKS[@]}"; do
        launch_one_background "${task_name}"
      done
      ;;
    "__run_one" )
      if [[ $# -ne 2 ]]; then
        echo "[ERROR] __run_one requires exactly one task name" >&2
        exit 1
      fi
      require_task_config "$2"
      run_one_foreground "$2"
      ;;
    "all" )
      mapfile -t tasks < <(available_tasks)
      for task_name in "${tasks[@]}"; do
        launch_one_background "${task_name}"
      done
      ;;
    "list" )
      available_tasks
      ;;
    "status" )
      show_status
      ;;
    "stop" )
      if [[ "${2:-}" == "" ]]; then
        echo "[ERROR] stop requires a task name or 'all'" >&2
        exit 1
      fi
      if [[ "$2" == "all" ]]; then
        for pid_file in "${BATCH_LOG_DIR}"/*.pid; do
          [[ -e "${pid_file}" ]] || continue
          stop_one "$(basename "${pid_file}" .pid)"
        done
      else
        stop_one "$2"
      fi
      ;;
    "-h" | "--help" | "help" )
      usage
      ;;
    * )
      for task_name in "$@"; do
        launch_one_background "${task_name}"
      done
      ;;
  esac
}

main "$@"
