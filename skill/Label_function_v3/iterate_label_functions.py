#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""Iterate SMAC skill label functions on a small pretrain batch.

Default workflow:
1. Copy label_functions_initial.py to label_functions_temp.py.
2. Sample episodes from the pretrain maps in a task config.
3. Split each episode into fixed-length segments and compute statistics.
4. Run each skill label function on every segment.
5. If multiple labels match, optionally ask an LLM to revise the temp script.
6. Save metrics and up to 10 process checkpoints.

The script reads DeepSeek configuration from skill/call_LLM/api.py.
Environment variables can override that file when needed.
"""

from __future__ import annotations

import argparse
import datetime as dt
import importlib.util
import json
import math
import random
import re
import shutil
import sys
import traceback
from collections import Counter
from pathlib import Path
from typing import Iterable

import h5py


THIS_DIR = Path(__file__).resolve().parent
SKILL_DIR = THIS_DIR.parent
CODE_ROOT = SKILL_DIR.parent
DATASET_ROOT = CODE_ROOT / "dataset"
TASK_CONFIG_DIR = CODE_ROOT / "src/config/tasks"
INITIAL_SCRIPT = THIS_DIR / "label_functions_initial.py"

sys.path.insert(0, str(SKILL_DIR))
sys.path.insert(0, str(CODE_ROOT))

from segment_stats_calculate import compute_segment_stats, infer_map_spec  # noqa: E402
from call_LLM.api import chat_completion, get_api_key, get_model  # noqa: E402
from prompt_v3 import (  # noqa: E402
    build_initial_label_function_prompt,
    build_revision_prompt,
    build_skill_add_prompt,
)


QUALITY_ALIASES = {
    "medium-expert": "medium",
    "medium_expert": "medium",
}


def china_now() -> str:
    return (dt.datetime.utcnow() + dt.timedelta(hours=8)).strftime("%Y-%m-%d %H:%M:%S")


def log_event(run_dir: Path, stage: str, message: str, **fields):
    payload = {
        "time_china": china_now(),
        "stage": stage,
        "message": message,
        **fields,
    }
    print(f"[{payload['time_china']}] [{stage}] {message}", flush=True)
    with (run_dir / "progress.log").open("a", encoding="utf-8") as f:
        f.write(json.dumps(payload, ensure_ascii=False) + "\n")
    (run_dir / "status.json").write_text(
        json.dumps(payload, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )


def parse_task_config(path: Path) -> tuple[list[str], dict[str, str]]:
    text = path.read_text(encoding="utf-8")
    tasks_match = re.search(r"pretrain_tasks:\s*\[([^\]]+)\]", text)
    if not tasks_match:
        raise ValueError(f"Cannot parse pretrain_tasks from {path}")
    tasks = [item.strip().strip("\"'") for item in tasks_match.group(1).split(",") if item.strip()]

    quality_block = re.search(r"pretrain_tasks_data_quality:\s*\{(.*?)\}", text, re.S)
    qualities: dict[str, str] = {}
    if quality_block:
        for key, value in re.findall(r'"?([A-Za-z0-9_]+)"?\s*:\s*"([^"]+)"', quality_block.group(1)):
            qualities[key] = QUALITY_ALIASES.get(value, value)
    return tasks, qualities


def find_dataset_file(task: str, quality: str) -> Path:
    candidates = sorted((DATASET_ROOT / task / quality).glob("*/part_0.h5"))
    if not candidates:
        raise FileNotFoundError(f"No part_0.h5 for task={task}, quality={quality}")
    return candidates[0]


def import_label_module(path: Path):
    spec = importlib.util.spec_from_file_location("active_label_functions", path)
    if spec is None or spec.loader is None:
        raise ImportError(f"Cannot import {path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    for attr in ["evaluate_segment", "score_segment", "SKILL_SETS"]:
        if not hasattr(module, attr):
            raise AttributeError(f"{path} must define {attr}")
    return module


def sample_episode_ids(num_eps: int, count: int, seed: int) -> list[int]:
    rng = random.Random(seed)
    if count >= num_eps:
        return list(range(num_eps))
    return sorted(rng.sample(range(num_eps), count))


def iter_episode_segments(
    h5_path: Path,
    episode_ids: Iterable[int],
    segment_len: int,
    keep_tail: bool,
    min_valid_steps: int,
) -> Iterable[dict]:
    spec = infer_map_spec(h5_path)

    with h5py.File(h5_path, "r") as f:
        states = f["state"]
        obs = f["obs"]
        actions = f["actions"]
        filled = f["filled"] if "filled" in f else None
        avail_actions = f["avail_actions"] if "avail_actions" in f else None
        T = states.shape[1]

        for ep in episode_ids:
            ep_filled = filled[ep] if filled is not None else None
            if ep_filled is None:
                valid_steps = list(range(T))
            else:
                valid_steps = [i for i, value in enumerate(ep_filled[:, 0]) if value > 0.5]
            if not valid_steps:
                continue

            last_valid = valid_steps[-1] + 1
            for start in range(0, last_valid, segment_len):
                end = min(start + segment_len, last_valid)
                if end - start < segment_len and not keep_tail:
                    continue
                if end - start < min_valid_steps:
                    continue

                filled_seg = ep_filled[start:end] if ep_filled is not None else None
                if filled_seg is None:
                    import numpy as np

                    filled_seg = np.ones((end - start, 1), dtype=np.float32)

                if int((filled_seg[:, 0] > 0.5).sum()) < min_valid_steps:
                    continue

                avail_seg = avail_actions[ep, start:end] if avail_actions is not None else None
                stats = compute_segment_stats(
                    state_seg=states[ep, start:end],
                    obs_seg=obs[ep, start:end],
                    actions_seg=actions[ep, start:end],
                    filled_seg=filled_seg,
                    spec=spec,
                    avail_actions_seg=avail_seg,
                )
                yield {
                    "map": spec.name,
                    "task_type": spec.task_type,
                    "file": str(h5_path),
                    "episode": int(ep),
                    "start": int(start),
                    "end": int(end),
                    "segment_len": int(end - start),
                    "stats": stats,
                }


def build_training_batch(task_config: Path, episodes_per_map: int, segment_len: int, seed: int) -> list[dict]:
    tasks, qualities = parse_task_config(task_config)
    batch: list[dict] = []

    for offset, task in enumerate(tasks):
        quality = qualities.get(task, "expert")
        h5_path = find_dataset_file(task, quality)
        with h5py.File(h5_path, "r") as f:
            episode_ids = sample_episode_ids(f["state"].shape[0], episodes_per_map, seed + offset)
        for segment in iter_episode_segments(
            h5_path=h5_path,
            episode_ids=episode_ids,
            segment_len=segment_len,
            keep_tail=True,
            min_valid_steps=2,
        ):
            segment["quality"] = quality
            batch.append(segment)
    return batch


def classify_case(matches: list[dict]) -> str:
    if len(matches) == 1:
        return "single"
    if len(matches) == 0:
        return "abstain"
    return "conflict"


def metric_snapshot(counts: Counter, processed: int) -> dict:
    denom = max(processed, 1)
    single_rate = counts["single"] / denom
    conflict_rate = counts["conflict"] / denom
    abstain_rate = counts["abstain"] / denom
    return {
        "processed_segments": processed,
        "single": counts["single"],
        "conflict": counts["conflict"],
        "abstain": counts["abstain"],
        "coverage_rate": (counts["single"] + counts["conflict"]) / denom,
        "single_label_rate": single_rate,
        "conflict_rate": conflict_rate,
        "abstain_rate": abstain_rate,
        "lf_objective_score": single_rate - conflict_rate - 0.7 * abstain_rate,
    }


def evaluation_score(counts: Counter, processed: int) -> float:
    """Small acceptance objective: reward unique labels, penalize abstain/conflict."""
    snapshot = metric_snapshot(counts, processed)
    return (
        snapshot["single_label_rate"]
        - snapshot["conflict_rate"]
        - 0.7 * snapshot["abstain_rate"]
    )


def evaluate_module_on_segments(module, segments: list[dict], skill_set: str) -> tuple[Counter, list[dict]]:
    counts: Counter = Counter()
    outcomes = []
    for segment in segments:
        matches = module.evaluate_segment(segment, skill_set)
        case = classify_case(matches)
        counts[case] += 1
        outcomes.append(
            {
                "case": case,
                "labels": [m["label"] for m in matches],
                "scores": {m["label"]: round(float(m.get("score", 0.0)), 4) for m in matches},
            }
        )
    return counts, outcomes


def single_preservation_rate(before_outcomes: list[dict], after_outcomes: list[dict]) -> float:
    single_indices = [i for i, item in enumerate(before_outcomes) if item["case"] == "single"]
    if not single_indices:
        return 1.0
    preserved = 0
    for i in single_indices:
        if after_outcomes[i]["case"] == "single" and after_outcomes[i]["labels"] == before_outcomes[i]["labels"]:
            preserved += 1
    return preserved / len(single_indices)


def failure_single_rate(outcomes: list[dict]) -> float:
    if not outcomes:
        return 1.0
    return sum(1 for item in outcomes if item["case"] == "single") / len(outcomes)


def segment_key(segment: dict) -> tuple:
    return (
        segment.get("file"),
        segment.get("episode"),
        segment.get("start"),
        segment.get("end"),
    )


def unique_segments(segments: list[dict]) -> list[dict]:
    seen = set()
    result = []
    for segment in segments:
        key = segment_key(segment)
        if key in seen:
            continue
        seen.add(key)
        result.append(segment)
    return result


def choose_representative_failures(failures: list[dict], max_cases: int) -> list[dict]:
    """Pick a compact, diverse counterexample set without increasing prompt size."""
    if max_cases <= 0:
        return []

    selected = []
    seen_keys = set()
    groups: dict[tuple, list[dict]] = {}
    for item in failures:
        segment = item["segment"]
        group_key = (
            item["case"],
            segment.get("map"),
            tuple(item.get("labels", [])),
        )
        groups.setdefault(group_key, []).append(item)

    for key in sorted(groups):
        item = groups[key][-1]
        skey = segment_key(item["segment"])
        if skey not in seen_keys:
            selected.append(item)
            seen_keys.add(skey)
        if len(selected) >= max_cases:
            return selected

    for item in reversed(failures):
        skey = segment_key(item["segment"])
        if skey in seen_keys:
            continue
        selected.append(item)
        seen_keys.add(skey)
        if len(selected) >= max_cases:
            break
    return selected


def choose_replay_segments(recent_outcomes: list[tuple[dict, str, list[str]]], max_cases: int) -> list[dict]:
    """Keep a small replay set of previously single labeled segments."""
    if max_cases <= 0:
        return []
    selected = []
    seen_labels = set()
    for segment, case, labels in reversed(recent_outcomes):
        if case != "single" or not labels:
            continue
        label = labels[0]
        if label in seen_labels:
            continue
        selected.append(segment)
        seen_labels.add(label)
        if len(selected) >= max_cases:
            return selected
    for segment, case, _ in reversed(recent_outcomes):
        if case != "single":
            continue
        if segment_key(segment) in {segment_key(item) for item in selected}:
            continue
        selected.append(segment)
        if len(selected) >= max_cases:
            break
    return selected


def extract_code_block(text: str) -> str:
    match = re.search(r"```(?:python)?\s*(.*?)```", text, re.S)
    return match.group(1).strip() if match else text.strip()


def call_llm_revision(messages: list[dict], model: str, run_dir: Path | None = None, purpose: str = "llm") -> str | None:
    if not get_api_key():
        if run_dir is not None:
            log_event(run_dir, "llm_call", "skipped LLM call because API key is empty", purpose=purpose, model=model)
        return None

    if run_dir is not None:
        log_event(run_dir, "llm_call", "sending LLM request", purpose=purpose, model=model)
    try:
        response = chat_completion(messages=messages, model=model)
    except Exception as exc:
        if run_dir is not None:
            log_event(run_dir, "llm_call", "LLM request failed", purpose=purpose, model=model, error=repr(exc))
        raise
    if run_dir is not None:
        log_event(run_dir, "llm_call", "LLM response received", purpose=purpose, model=model)
    return response.choices[0].message.content


def infer_task_type_from_skill_set(skill_set: str) -> str:
    if skill_set.startswith("marine_"):
        return "marine"
    if skill_set.startswith("stalker_zealot_"):
        return "stalker_zealot"
    raise ValueError(f"Cannot infer task type from skill set: {skill_set}")


def generate_initial_with_llm(module, skill_set: str, model: str, temp_script: Path, run_dir: Path | None = None) -> bool:
    seed_source = INITIAL_SCRIPT.read_text(encoding="utf-8")
    task_type = infer_task_type_from_skill_set(skill_set)
    skill_labels = list(module.SKILL_SETS[skill_set])
    stats_schema = (
        [
            "attack_ratio",
            "move_ratio",
            "stop_ratio",
            "same_target_ratio",
            "target_switch_count",
            "enemy_hp_drop_norm",
            "ally_hp_drop_norm",
            "enemy_death_count",
            "ally_death_count",
            "mean_enemy_distance_change",
            "team_center_enemy_distance_change",
            "team_spread_change",
            "attack_available_ratio",
            "any_enemy_in_attack_range_ratio",
            "mean_available_enemy_count",
            "obs_mean_enemy_distance",
            "obs_min_enemy_distance",
            "visible_ally_ratio",
            "obs_mean_ally_distance",
            "move_available_ratio",
        ]
        if task_type == "marine"
        else [
            "attack_ratio",
            "move_ratio",
            "stop_ratio",
            "same_target_ratio",
            "target_switch_count",
            "enemy_hp_drop_norm",
            "ally_hp_drop_norm",
            "enemy_death_count",
            "ally_death_count",
            "mean_enemy_distance_change",
            "team_center_enemy_distance_change",
            "team_spread_change",
            "attack_available_ratio",
            "any_enemy_in_attack_range_ratio",
            "mean_available_enemy_count",
            "obs_mean_enemy_distance",
            "obs_min_enemy_distance",
            "visible_ally_ratio",
            "obs_mean_ally_distance",
            "move_available_ratio",
            "zealot_mean_enemy_distance",
            "stalker_mean_enemy_distance",
            "zealot_enemy_distance_change",
            "stalker_enemy_distance_change",
            "zealot_hp_shield_drop_norm",
            "stalker_hp_shield_drop_norm",
            "zealot_attack_ratio",
            "stalker_attack_ratio",
            "frontline_gap",
        ]
    )
    messages = build_initial_label_function_prompt(
        task_type=task_type,
        skill_set=skill_set,
        skill_labels=skill_labels,
        stats_schema=stats_schema,
        seed_source=seed_source,
    )
    content = call_llm_revision(messages, model, run_dir=run_dir, purpose="initial_generation")
    if not content:
        return False

    candidate = extract_code_block(content)
    previous = temp_script.read_text(encoding="utf-8")
    temp_script.write_text(candidate + "\n", encoding="utf-8")
    try:
        generated = import_label_module(temp_script)
        if skill_set not in generated.SKILL_SETS:
            raise ValueError(f"generated script missing skill set {skill_set}")
        return True
    except Exception:
        temp_script.write_text(previous, encoding="utf-8")
        raise


def try_apply_revision(
    *,
    module,
    issue_type: str,
    issue_segments: list[dict],
    skill_set: str,
    issue_labels: list[str],
    model: str,
    metrics: dict,
    eval_segments: list[dict],
    replay_segments: list[dict],
    min_counterexample_single_rate: float,
    min_replay_single_preservation: float,
    dry_run_llm: bool,
    temp_script: Path,
    run_dir: Path | None = None,
) -> tuple[object, bool]:
    if dry_run_llm:
        return module, False

    current_source = temp_script.read_text(encoding="utf-8")
    issue_segments = unique_segments(issue_segments)
    replay_segments = unique_segments(replay_segments)
    eval_segments = unique_segments(eval_segments + issue_segments + replay_segments)
    before_counts, before_eval_outcomes = evaluate_module_on_segments(module, eval_segments, skill_set)
    before_score = evaluation_score(before_counts, len(eval_segments))
    _, issue_before_outcomes = evaluate_module_on_segments(module, issue_segments, skill_set)
    _, replay_before_outcomes = evaluate_module_on_segments(module, replay_segments, skill_set)
    messages = build_revision_prompt(
        task_type=issue_segments[0]["task_type"],
        skill_set=skill_set,
        issue_type=issue_type,
        issue_labels=issue_labels,
        issue_segments=issue_segments,
        current_source=current_source,
        recent_metrics=metrics,
        current_outcomes=issue_before_outcomes,
    )
    content = call_llm_revision(messages, model, run_dir=run_dir, purpose=f"{issue_type}_revision")
    if not content:
        return module, False

    candidate = extract_code_block(content)
    temp_script.write_text(candidate + "\n", encoding="utf-8")

    try:
        new_module = import_label_module(temp_script)
        after_counts, after_eval_outcomes = evaluate_module_on_segments(new_module, eval_segments, skill_set)
        after_score = evaluation_score(after_counts, len(eval_segments))
        _, issue_after_outcomes = evaluate_module_on_segments(new_module, issue_segments, skill_set)
        _, replay_after_outcomes = evaluate_module_on_segments(new_module, replay_segments, skill_set)

        counterexample_ok = failure_single_rate(issue_after_outcomes) >= min_counterexample_single_rate
        replay_ok = (
            single_preservation_rate(replay_before_outcomes, replay_after_outcomes)
            >= min_replay_single_preservation
        )

        score_ok = after_score >= before_score
        failure_not_worse = (
            after_counts["conflict"] <= before_counts["conflict"]
            and after_counts["abstain"] <= before_counts["abstain"]
        )
        single_not_worse = after_counts["single"] >= before_counts["single"]
        if counterexample_ok and replay_ok and score_ok and failure_not_worse and single_not_worse:
            return new_module, True
    except Exception:
        pass

    temp_script.write_text(current_source, encoding="utf-8")
    return module, False


def try_apply_skill_add_revision(
    *,
    module,
    abstain_segments: list[dict],
    skill_set: str,
    model: str,
    metrics: dict,
    eval_segments: list[dict],
    replay_segments: list[dict],
    max_new_skills: int,
    min_replay_single_preservation: float,
    dry_run_llm: bool,
    temp_script: Path,
    run_dir: Path | None = None,
) -> tuple[object, bool]:
    if dry_run_llm or not abstain_segments:
        return module, False

    current_source = temp_script.read_text(encoding="utf-8")
    abstain_segments = unique_segments(abstain_segments)
    replay_segments = unique_segments(replay_segments)
    eval_segments = unique_segments(eval_segments + abstain_segments + replay_segments)

    before_labels = list(module.SKILL_SETS[skill_set])
    before_label_count = len(before_labels)
    before_counts, _ = evaluate_module_on_segments(module, eval_segments, skill_set)
    before_score = evaluation_score(before_counts, len(eval_segments))
    _, issue_before_outcomes = evaluate_module_on_segments(module, abstain_segments, skill_set)
    _, replay_before_outcomes = evaluate_module_on_segments(module, replay_segments, skill_set)

    messages = build_skill_add_prompt(
        task_type=abstain_segments[0]["task_type"],
        skill_set=skill_set,
        active_skill_labels=before_labels,
        abstain_segments=abstain_segments,
        current_source=current_source,
        recent_metrics=metrics,
        current_outcomes=issue_before_outcomes,
        max_new_skills=max_new_skills,
    )
    content = call_llm_revision(messages, model, run_dir=run_dir, purpose="skill_add_review")
    if not content:
        return module, False

    candidate = extract_code_block(content)
    temp_script.write_text(candidate + "\n", encoding="utf-8")

    try:
        new_module = import_label_module(temp_script)
        after_labels = list(new_module.SKILL_SETS[skill_set])
        label_growth = len(after_labels) - before_label_count
        if label_growth <= 0 or label_growth > max_new_skills:
            raise ValueError(f"invalid skill label growth: {label_growth}")
        if before_labels != after_labels[:before_label_count]:
            raise ValueError("existing skill labels were removed, renamed, or reordered")
        for label in after_labels:
            if label not in new_module.LABEL_FUNCTIONS:
                raise ValueError(f"missing LABEL_FUNCTIONS entry for {label}")

        after_counts, _ = evaluate_module_on_segments(new_module, eval_segments, skill_set)
        after_score = evaluation_score(after_counts, len(eval_segments))
        _, issue_after_outcomes = evaluate_module_on_segments(new_module, abstain_segments, skill_set)
        _, replay_after_outcomes = evaluate_module_on_segments(new_module, replay_segments, skill_set)

        issue_before_counts = Counter(item["case"] for item in issue_before_outcomes)
        issue_after_counts = Counter(item["case"] for item in issue_after_outcomes)
        replay_ok = (
            single_preservation_rate(replay_before_outcomes, replay_after_outcomes)
            >= min_replay_single_preservation
        )
        issue_improved = (
            issue_after_counts["single"] > issue_before_counts["single"]
            and issue_after_counts["conflict"] <= issue_before_counts["conflict"]
            and issue_after_counts["abstain"] < issue_before_counts["abstain"]
        )
        eval_ok = (
            after_score >= before_score
            and after_counts["conflict"] <= before_counts["conflict"]
            and after_counts["abstain"] <= before_counts["abstain"]
            and after_counts["single"] >= before_counts["single"]
        )
        if issue_improved and replay_ok and eval_ok:
            return new_module, True
    except Exception as exc:
        if run_dir is not None:
            log_event(run_dir, "skill_add_review", "candidate rejected", error=repr(exc))

    temp_script.write_text(current_source, encoding="utf-8")
    return module, False


def prune_resolved_failures(failure_buffer: list[dict], module, skill_set: str) -> list[dict]:
    unresolved = []
    for item in failure_buffer:
        matches = module.evaluate_segment(item["segment"], skill_set)
        if classify_case(matches) == "single":
            continue
        unresolved.append(item)
    return unresolved


def checkpoint_indices(total: int, max_checkpoints: int) -> set[int]:
    if total <= 0 or max_checkpoints <= 0:
        return set()
    return {max(1, math.ceil(total * i / max_checkpoints)) for i in range(1, max_checkpoints + 1)}


def save_checkpoint(index: int, temp_script: Path, run_dir: Path):
    shutil.copy2(temp_script, run_dir / f"label_functions_checkpoint_{index:02d}.py")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--task-config", default=str(TASK_CONFIG_DIR / "marine-easy-expert.yaml"))
    parser.add_argument("--skill-set", default="marine_skills_5")
    parser.add_argument("--episodes-per-map", type=int, default=100)
    parser.add_argument("--segment-len", type=int, default=5)
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--model", default=get_model())
    parser.add_argument("--max-conflict-revisions", type=int, default=1)
    parser.add_argument("--max-abstain-revisions", type=int, default=1)
    parser.add_argument(
        "--failure-revision-every",
        type=int,
        default=20,
        help="V2: call LLM once every N accumulated conflict/abstain counterexamples.",
    )
    parser.add_argument(
        "--failure-case-window",
        type=int,
        default=6,
        help="V2: number of representative counterexamples shown to the LLM.",
    )
    parser.add_argument(
        "--replay-case-window",
        type=int,
        default=8,
        help="V2: number of prior single-label replay examples used for acceptance.",
    )
    parser.add_argument(
        "--min-counterexample-single-rate",
        type=float,
        default=1.0,
        help="V2: accepted revisions must turn this fraction of counterexamples into single labels.",
    )
    parser.add_argument(
        "--min-replay-single-preservation",
        type=float,
        default=1.0,
        help="V2: accepted revisions must preserve this fraction of replay single labels.",
    )
    parser.add_argument(
        "--skill-add-review-every",
        type=int,
        default=20,
        help="V3: review abstain buffer for a possible new skill every N new abstain cases. Use 0 to disable.",
    )
    parser.add_argument(
        "--skill-add-case-window",
        type=int,
        default=0,
        help="V3: representative abstain cases shown to the skill-add prompt. Use 0 to show all buffered abstain cases.",
    )
    parser.add_argument(
        "--max-skill-add-reviews",
        type=int,
        default=-1,
        help="V3: maximum low-frequency skill-add LLM reviews per run. Use -1 for no limit.",
    )
    parser.add_argument(
        "--max-new-skills-per-review",
        type=int,
        default=1,
        help="V3: maximum number of new active skills accepted in one skill-add review.",
    )
    parser.add_argument(
        "--abstain-revision-every",
        type=int,
        default=20,
        help="Call LLM once every N accumulated abstain cases. Use 0 to disable abstain revisions.",
    )
    parser.add_argument(
        "--abstain-case-window",
        type=int,
        default=5,
        help="Number of recent abstain segments shown to the LLM revision prompt.",
    )
    parser.add_argument(
        "--revision-eval-window",
        type=int,
        default=80,
        help="Recent processed segments used to accept/reject an LLM revision.",
    )
    parser.add_argument("--max-checkpoints", type=int, default=10)
    parser.add_argument("--progress-every", type=int, default=10, help="Print/write progress every N processed segments.")
    parser.add_argument("--run-dir", type=str, default=None, help="Directory for all outputs of this run.")
    parser.add_argument("--run-start-time", type=str, default=None, help="Human-readable China-time timestamp recorded in run_config.json.")
    parser.add_argument("--dry-run-llm", action="store_true", help="Never call LLM; only report conflicts.")
    parser.add_argument(
        "--skip-initial-llm",
        action="store_true",
        help="Use checked-in initial rules instead of asking the model to generate the initial temp script.",
    )
    args = parser.parse_args()

    task_config = Path(args.task_config)
    run_dir = Path(args.run_dir) if args.run_dir else THIS_DIR
    run_dir.mkdir(parents=True, exist_ok=True)
    temp_script = run_dir / "label_functions_temp.py"
    metrics_jsonl = run_dir / "iteration_metrics.jsonl"
    conflict_jsonl = run_dir / "conflict_cases.jsonl"
    abstain_jsonl = run_dir / "abstain_cases.jsonl"
    (run_dir / "progress.log").write_text("", encoding="utf-8")
    log_event(run_dir, "init", "run directory prepared", output_dir=str(run_dir), task_config=str(task_config), skill_set=args.skill_set)

    shutil.copy2(INITIAL_SCRIPT, run_dir / "label_functions_initial_seed.py")
    shutil.copy2(INITIAL_SCRIPT, temp_script)
    module = import_label_module(temp_script)
    log_event(run_dir, "init", "seed label function copied and imported", temp_script=str(temp_script))
    if args.skill_set not in module.SKILL_SETS:
        raise ValueError(f"Unknown skill set {args.skill_set}; choices={sorted(module.SKILL_SETS)}")

    run_config = {
        "run_start_time_china": args.run_start_time,
        "task_config": str(task_config),
        "skill_set": args.skill_set,
        "episodes_per_map": args.episodes_per_map,
        "segment_len": args.segment_len,
        "seed": args.seed,
        "model": args.model,
        "max_conflict_revisions": args.max_conflict_revisions,
        "max_abstain_revisions": args.max_abstain_revisions,
        "failure_revision_every": args.failure_revision_every,
        "failure_case_window": args.failure_case_window,
        "replay_case_window": args.replay_case_window,
        "min_counterexample_single_rate": args.min_counterexample_single_rate,
        "min_replay_single_preservation": args.min_replay_single_preservation,
        "skill_add_review_every": args.skill_add_review_every,
        "skill_add_case_window": args.skill_add_case_window,
        "max_skill_add_reviews": args.max_skill_add_reviews,
        "max_new_skills_per_review": args.max_new_skills_per_review,
        "abstain_revision_every": args.abstain_revision_every,
        "abstain_case_window": args.abstain_case_window,
        "revision_eval_window": args.revision_eval_window,
        "max_checkpoints": args.max_checkpoints,
        "progress_every": args.progress_every,
        "dry_run_llm": args.dry_run_llm,
        "skip_initial_llm": args.skip_initial_llm,
    }
    (run_dir / "run_config.json").write_text(json.dumps(run_config, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    initial_generated_by_model = False
    if not args.dry_run_llm and not args.skip_initial_llm:
        log_event(run_dir, "llm_initial", "calling LLM to generate initial label functions", model=args.model)
        initial_generated_by_model = generate_initial_with_llm(module, args.skill_set, args.model, temp_script, run_dir=run_dir)
        module = import_label_module(temp_script)
        log_event(run_dir, "llm_initial", "initial label functions generated and imported", model=args.model)
    else:
        log_event(run_dir, "llm_initial", "skipped LLM initial generation", dry_run_llm=args.dry_run_llm, skip_initial_llm=args.skip_initial_llm)

    log_event(run_dir, "data", "building sampled segment batch", episodes_per_map=args.episodes_per_map, segment_len=args.segment_len)
    batch = build_training_batch(task_config, args.episodes_per_map, args.segment_len, args.seed)
    log_event(run_dir, "data", "sampled segment batch ready", total_segments=len(batch))
    checkpoints = checkpoint_indices(len(batch), args.max_checkpoints)
    counts: Counter = Counter()
    revision_count = 0
    skill_add_review_count = 0

    metrics_jsonl.write_text("", encoding="utf-8")
    conflict_jsonl.write_text("", encoding="utf-8")
    abstain_jsonl.write_text("", encoding="utf-8")

    recent_segments: list[dict] = []
    recent_abstains: list[dict] = []
    recent_outcomes: list[tuple[dict, str, list[str]]] = []
    failure_buffer: list[dict] = []
    failures_since_revision = 0
    abstains_since_skill_review = 0
    failure_buffer_limit = max(
        args.failure_case_window * 4,
        args.skill_add_review_every * 2,
        args.skill_add_case_window * 4,
        1,
    )
    if args.skill_add_case_window <= 0:
        failure_buffer_limit = max(failure_buffer_limit, args.skill_add_review_every * 4, 1)

    with metrics_jsonl.open("a", encoding="utf-8") as metrics_f, \
            conflict_jsonl.open("a", encoding="utf-8") as conflict_f, \
            abstain_jsonl.open("a", encoding="utf-8") as abstain_f:
        for idx, segment in enumerate(batch, start=1):
            matches = module.evaluate_segment(segment, args.skill_set)
            case = classify_case(matches)
            match_labels = [m["label"] for m in matches]
            counts[case] += 1
            recent_segments.append(segment)
            recent_segments = recent_segments[-max(args.revision_eval_window, 1):]
            recent_outcomes.append((segment, case, match_labels))
            recent_outcomes = recent_outcomes[-max(args.revision_eval_window, 1):]

            if idx == 1 or idx % max(args.progress_every, 1) == 0:
                progress = metric_snapshot(counts, idx)
                log_event(
                    run_dir,
                    "progress",
                    f"processed {idx}/{len(batch)} segments",
                    total_segments=len(batch),
                    **progress,
                )

            if case == "conflict":
                log_event(
                    run_dir,
                    "conflict",
                    "label conflict detected",
                    index=idx,
                    labels=match_labels,
                    map=segment.get("map"),
                    episode=segment.get("episode"),
                    start=segment.get("start"),
                    end=segment.get("end"),
                )
                failure_buffer.append({"index": idx, "case": case, "segment": segment, "labels": match_labels})
                failure_buffer = failure_buffer[-failure_buffer_limit:]
                failures_since_revision += 1
                conflict_f.write(
                    json.dumps(
                        {
                            "index": idx,
                            "segment": segment,
                            "before_labels": match_labels,
                            "after_labels": match_labels,
                            "revised": False,
                        },
                        ensure_ascii=False,
                    )
                    + "\n"
                )
                conflict_f.flush()

            if case == "abstain":
                recent_abstains.append(segment)
                recent_abstains = recent_abstains[-max(args.abstain_case_window, 1):]
                abstain_record = {
                    "index": idx,
                    "segment": segment,
                    "revised": False,
                }
                failure_buffer.append({"index": idx, "case": case, "segment": segment, "labels": []})
                failure_buffer = failure_buffer[-failure_buffer_limit:]
                failures_since_revision += 1
                abstains_since_skill_review += 1
                abstain_f.write(json.dumps(abstain_record, ensure_ascii=False) + "\n")
                abstain_f.flush()

            should_revise_failures = (
                args.failure_revision_every > 0
                and failures_since_revision >= args.failure_revision_every
                and bool(failure_buffer)
            )
            if should_revise_failures:
                selected_failures = choose_representative_failures(failure_buffer, args.failure_case_window)
                issue_segments = [item["segment"] for item in selected_failures]
                issue_types = sorted({item["case"] for item in selected_failures})
                issue_labels = sorted(
                    {
                        label
                        for item in selected_failures
                        for label in (item.get("labels") or list(module.SKILL_SETS[args.skill_set]))
                    }
                )
                if not issue_labels:
                    issue_labels = list(module.SKILL_SETS[args.skill_set])
                replay_segments = choose_replay_segments(recent_outcomes, args.replay_case_window)
                before = metric_snapshot(counts, idx)

                if not args.dry_run_llm:
                    log_event(
                        run_dir,
                        "llm_revision",
                        "calling LLM to repair failure counterexamples",
                        index=idx,
                        issue_types=issue_types,
                        counterexamples=len(issue_segments),
                        replay_examples=len(replay_segments),
                    )
                module, changed = try_apply_revision(
                    module=module,
                    issue_type="mixed_failure",
                    issue_segments=issue_segments,
                    skill_set=args.skill_set,
                    issue_labels=issue_labels,
                    model=args.model,
                    metrics=before,
                    eval_segments=recent_segments,
                    replay_segments=replay_segments,
                    min_counterexample_single_rate=args.min_counterexample_single_rate,
                    min_replay_single_preservation=args.min_replay_single_preservation,
                    dry_run_llm=args.dry_run_llm,
                    temp_script=temp_script,
                    run_dir=run_dir,
                )
                if changed:
                    revision_count += 1
                    failures_since_revision = 0
                    failure_buffer = prune_resolved_failures(failure_buffer, module, args.skill_set)
                    log_event(run_dir, "llm_revision", "LLM failure repair accepted", index=idx, revision_count=revision_count)
                else:
                    failures_since_revision = max(args.failure_revision_every - 1, 0)
                    if not args.dry_run_llm:
                        log_event(run_dir, "llm_revision", "no accepted repair for failure counterexamples", index=idx)

            abstain_items = [item for item in failure_buffer if item["case"] == "abstain"]
            should_review_skill_add = (
                args.skill_add_review_every > 0
                and (args.max_skill_add_reviews < 0 or skill_add_review_count < args.max_skill_add_reviews)
                and abstains_since_skill_review >= args.skill_add_review_every
                and bool(abstain_items)
            )
            if should_review_skill_add:
                if args.skill_add_case_window <= 0:
                    selected_abstains = abstain_items
                else:
                    selected_abstains = choose_representative_failures(abstain_items, args.skill_add_case_window)
                issue_segments = [item["segment"] for item in selected_abstains]
                replay_segments = choose_replay_segments(recent_outcomes, args.replay_case_window)
                before = metric_snapshot(counts, idx)

                if not args.dry_run_llm:
                    log_event(
                        run_dir,
                        "skill_add_review",
                        "calling LLM to review abstain buffer for possible new skill",
                        index=idx,
                        abstain_buffer_size=len(abstain_items),
                        review_examples=len(issue_segments),
                        replay_examples=len(replay_segments),
                        review_count=skill_add_review_count + 1,
                    )
                module, changed = try_apply_skill_add_revision(
                    module=module,
                    abstain_segments=issue_segments,
                    skill_set=args.skill_set,
                    model=args.model,
                    metrics=before,
                    eval_segments=recent_segments,
                    replay_segments=replay_segments,
                    max_new_skills=args.max_new_skills_per_review,
                    min_replay_single_preservation=args.min_replay_single_preservation,
                    dry_run_llm=args.dry_run_llm,
                    temp_script=temp_script,
                    run_dir=run_dir,
                )
                skill_add_review_count += 1
                abstains_since_skill_review = 0
                if changed:
                    revision_count += 1
                    failure_buffer = prune_resolved_failures(failure_buffer, module, args.skill_set)
                    log_event(
                        run_dir,
                        "skill_add_review",
                        "LLM skill-add revision accepted",
                        index=idx,
                        revision_count=revision_count,
                        active_skills=list(module.SKILL_SETS[args.skill_set]),
                    )
                elif not args.dry_run_llm:
                    log_event(
                        run_dir,
                        "skill_add_review",
                        "no accepted skill-add revision",
                        index=idx,
                        review_count=skill_add_review_count,
                    )

            if idx in checkpoints:
                checkpoint_no = sorted(checkpoints).index(idx) + 1
                save_checkpoint(checkpoint_no, temp_script, run_dir)
                log_event(run_dir, "checkpoint", "saved label function checkpoint", checkpoint=checkpoint_no, index=idx)

            metrics = metric_snapshot(counts, idx)
            metrics["revision_count"] = revision_count
            metrics["skill_add_review_count"] = skill_add_review_count
            metrics["active_skill_count"] = len(module.SKILL_SETS[args.skill_set])
            metrics["model"] = args.model
            metrics["initial_generated_by_model"] = initial_generated_by_model
            metrics["skill_set"] = args.skill_set
            metrics_f.write(json.dumps(metrics, ensure_ascii=False) + "\n")
            metrics_f.flush()

    save_checkpoint(args.max_checkpoints, temp_script, run_dir)
    summary = metric_snapshot(counts, len(batch))
    summary["revision_count"] = revision_count
    summary["skill_add_review_count"] = skill_add_review_count
    summary["active_skill_count"] = len(module.SKILL_SETS[args.skill_set])
    summary["active_skills"] = list(module.SKILL_SETS[args.skill_set])
    summary["model"] = args.model
    summary["initial_generated_by_model"] = initial_generated_by_model
    summary["segments"] = len(batch)
    (run_dir / "summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    log_event(run_dir, "done", "iteration completed", **summary)
    print(json.dumps(summary, indent=2, ensure_ascii=False))
    print(f"Run dir: {run_dir}")
    print(f"Temp script: {temp_script}")
    print(f"Metrics: {metrics_jsonl}")
    print(f"Conflicts: {conflict_jsonl}")
    print(f"Abstains: {abstain_jsonl}")


if __name__ == "__main__":
    try:
        main()
    except Exception:
        print("[ERROR] label function iteration failed", flush=True)
        traceback.print_exc()
        raise
