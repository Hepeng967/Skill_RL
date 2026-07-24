#!/usr/bin/env bash
set -euo pipefail

SKILL_ROOT="/data/hp/SKILL_RL/new/code/skill"
LF_ROOT="${SKILL_ROOT}/Label_function_v3"
TASK_CONFIG="${TASK_CONFIG:-/data/hp/SKILL_RL/new/code/src/config/tasks/marine-easy-expert.yaml}"
SKILL_SET="${SKILL_SET:-marine_skills_5}"
EPISODES_PER_MAP="${EPISODES_PER_MAP:-100}"
SEGMENT_LEN="${SEGMENT_LEN:-5}"
SEED="${SEED:-1}"
MAX_CHECKPOINTS="${MAX_CHECKPOINTS:-10}"
PROGRESS_EVERY="${PROGRESS_EVERY:-10}"
DRY_RUN_LLM="${DRY_RUN_LLM:-0}"
SKIP_INITIAL_LLM="${SKIP_INITIAL_LLM:-0}"

# Counterexample-repair controls. Increase FAILURE_REVISION_EVERY to save tokens.
FAILURE_REVISION_EVERY="${FAILURE_REVISION_EVERY:-20}"
FAILURE_CASE_WINDOW="${FAILURE_CASE_WINDOW:-6}"
REPLAY_CASE_WINDOW="${REPLAY_CASE_WINDOW:-8}"
REVISION_EVAL_WINDOW="${REVISION_EVAL_WINDOW:-80}"
MIN_COUNTEREXAMPLE_SINGLE_RATE="${MIN_COUNTEREXAMPLE_SINGLE_RATE:-1.0}"
MIN_REPLAY_SINGLE_PRESERVATION="${MIN_REPLAY_SINGLE_PRESERVATION:-1.0}"

TASK_NAME="$(basename "${TASK_CONFIG}" .yaml)"
CHINA_TIME="$(TZ=Asia/Shanghai date '+%Y-%m-%d_%H-%M-%S')"
RUN_NAME="${CHINA_TIME}_${TASK_NAME}_${SKILL_SET}_v3"
RUN_DIR="${LF_ROOT}/runs/${RUN_NAME}"

mkdir -p "${RUN_DIR}"
: > "${RUN_DIR}/console.log"

echo "China time: ${CHINA_TIME}" | tee -a "${RUN_DIR}/console.log"
echo "Task config: ${TASK_CONFIG}" | tee -a "${RUN_DIR}/console.log"
echo "Skill set: ${SKILL_SET}" | tee -a "${RUN_DIR}/console.log"
echo "Run dir: ${RUN_DIR}" | tee -a "${RUN_DIR}/console.log"
echo "Skip initial LLM: ${SKIP_INITIAL_LLM}" | tee -a "${RUN_DIR}/console.log"
echo "Failure revision every: ${FAILURE_REVISION_EVERY}" | tee -a "${RUN_DIR}/console.log"
echo "Failure case window: ${FAILURE_CASE_WINDOW}" | tee -a "${RUN_DIR}/console.log"
echo "Replay case window: ${REPLAY_CASE_WINDOW}" | tee -a "${RUN_DIR}/console.log"

EXTRA_ARGS=()
if [[ "${DRY_RUN_LLM}" == "1" ]]; then
  EXTRA_ARGS+=("--dry-run-llm")
fi
if [[ "${SKIP_INITIAL_LLM}" == "1" ]]; then
  EXTRA_ARGS+=("--skip-initial-llm")
fi

conda run -n SMAC python -u "${LF_ROOT}/iterate_label_functions.py" \
  --task-config "${TASK_CONFIG}" \
  --skill-set "${SKILL_SET}" \
  --episodes-per-map "${EPISODES_PER_MAP}" \
  --segment-len "${SEGMENT_LEN}" \
  --seed "${SEED}" \
  --max-checkpoints "${MAX_CHECKPOINTS}" \
  --failure-revision-every "${FAILURE_REVISION_EVERY}" \
  --failure-case-window "${FAILURE_CASE_WINDOW}" \
  --replay-case-window "${REPLAY_CASE_WINDOW}" \
  --revision-eval-window "${REVISION_EVAL_WINDOW}" \
  --min-counterexample-single-rate "${MIN_COUNTEREXAMPLE_SINGLE_RATE}" \
  --min-replay-single-preservation "${MIN_REPLAY_SINGLE_PRESERVATION}" \
  --skill-add-review-every "${SKILL_ADD_REVIEW_EVERY:-20}" \
  --skill-add-case-window "${SKILL_ADD_CASE_WINDOW:-0}" \
  --max-skill-add-reviews "${MAX_SKILL_ADD_REVIEWS:--1}" \
  --max-new-skills-per-review "${MAX_NEW_SKILLS_PER_REVIEW:-1}" \
  --progress-every "${PROGRESS_EVERY}" \
  --run-dir "${RUN_DIR}" \
  --run-start-time "${CHINA_TIME}" \
  "${EXTRA_ARGS[@]}" 2>&1 | tee -a "${RUN_DIR}/console.log"
