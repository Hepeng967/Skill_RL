#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""Visualize final LF skill labels on sampled SMAC episodes.

The figure has one column per map task and one row per sampled episode. Each
episode is drawn as a timeline of fixed-length segments colored by the label
function result.
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import random
import sys
from collections import Counter, defaultdict
from pathlib import Path

import h5py
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Patch


THIS_DIR = Path(__file__).resolve().parent
SKILL_DIR = THIS_DIR.parent
CODE_ROOT = SKILL_DIR.parent
DATASET_ROOT = CODE_ROOT / "dataset"

sys.path.insert(0, str(SKILL_DIR))

from segment_stats_calculate import compute_segment_stats, infer_map_spec  # noqa: E402


DEFAULT_RUN_DIR = (
    THIS_DIR
    / "runs/2026-06-03_02-16-09_marine-easy-expert_marine_skills_5"
)

SKILL_COLORS = {
    "INITIAL_FORMING_ADVANCE": "#4C78A8",
    "FOCUS_FIRE": "#F58518",
    "HIT_AND_RUN": "#54A24B",
    "DISPERSE_LINEUP": "#B279A2",
    "GROUPING_REGROUP": "#E45756",
    "ABSTAIN": "#C7C7C7",
    "CONFLICT": "#111111",
}

EXTRA_COLORS = [
    "#72B7B2",
    "#EECA3B",
    "#FF9DA6",
    "#9D755D",
    "#BAB0AC",
    "#A0CBE8",
    "#FFBE7D",
    "#8CD17D",
]


def color_for_label(label: str) -> str:
    if label not in SKILL_COLORS:
        extra_index = len([key for key in SKILL_COLORS if key not in {"ABSTAIN", "CONFLICT"}])
        SKILL_COLORS[label] = EXTRA_COLORS[extra_index % len(EXTRA_COLORS)]
    return SKILL_COLORS[label]


def import_label_module(path: Path):
    spec = importlib.util.spec_from_file_location("visualized_label_functions", path)
    if spec is None or spec.loader is None:
        raise ImportError(f"Cannot import label function module from {path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    for attr in ["evaluate_segment", "SKILL_SETS"]:
        if not hasattr(module, attr):
            raise AttributeError(f"{path} must define {attr}")
    return module


def find_dataset_file(task: str, quality: str) -> Path:
    candidates = sorted((DATASET_ROOT / task / quality).glob("*/part_0.h5"))
    if not candidates:
        raise FileNotFoundError(f"No part_0.h5 found for task={task}, quality={quality}")
    return candidates[0]


def valid_episode_length(filled_ep: np.ndarray | None, total_steps: int) -> int:
    if filled_ep is None:
        return total_steps
    valid_steps = [i for i, value in enumerate(filled_ep[:, 0]) if value > 0.5]
    return valid_steps[-1] + 1 if valid_steps else 0


def label_episode_segments(
    *,
    h5_path: Path,
    episode_id: int,
    segment_len: int,
    min_valid_steps: int,
    module,
    skill_set: str,
) -> list[dict]:
    spec = infer_map_spec(h5_path)
    with h5py.File(h5_path, "r") as f:
        states = f["state"]
        obs = f["obs"]
        actions = f["actions"]
        filled = f["filled"] if "filled" in f else None
        avail_actions = f["avail_actions"] if "avail_actions" in f else None
        total_steps = states.shape[1]
        ep_filled = filled[episode_id] if filled is not None else None
        last_valid = valid_episode_length(ep_filled, total_steps)

        labels = []
        for start in range(0, last_valid, segment_len):
            end = min(start + segment_len, last_valid)
            if end - start < min_valid_steps:
                continue

            filled_seg = ep_filled[start:end] if ep_filled is not None else None
            if filled_seg is None:
                filled_seg = np.ones((end - start, 1), dtype=np.float32)
            if int((filled_seg[:, 0] > 0.5).sum()) < min_valid_steps:
                continue

            avail_seg = avail_actions[episode_id, start:end] if avail_actions is not None else None
            stats = compute_segment_stats(
                state_seg=states[episode_id, start:end],
                obs_seg=obs[episode_id, start:end],
                actions_seg=actions[episode_id, start:end],
                filled_seg=filled_seg,
                spec=spec,
                avail_actions_seg=avail_seg,
            )
            segment = {
                "map": spec.name,
                "task_type": spec.task_type,
                "file": str(h5_path),
                "episode": int(episode_id),
                "start": int(start),
                "end": int(end),
                "segment_len": int(end - start),
                "stats": stats,
            }
            matches = module.evaluate_segment(segment, skill_set)
            if len(matches) == 1:
                label = matches[0]["label"]
            elif len(matches) == 0:
                label = "ABSTAIN"
            else:
                label = "CONFLICT"

            labels.append(
                {
                    "start": int(start),
                    "end": int(end),
                    "label": label,
                    "match_labels": [m["label"] for m in matches],
                }
            )
        return labels


def sample_episode_ids(h5_path: Path, count: int, seed: int) -> list[int]:
    rng = random.Random(seed)
    with h5py.File(h5_path, "r") as f:
        num_eps = f["state"].shape[0]
    if count >= num_eps:
        return list(range(num_eps))
    return sorted(rng.sample(range(num_eps), count))


def plot_episode_labels(results: dict, output: Path, title: str):
    tasks = list(results)
    rows = max(len(items) for items in results.values())
    fig, axes = plt.subplots(
        nrows=rows,
        ncols=len(tasks),
        figsize=(15, max(7, rows * 0.62)),
        sharex=False,
        sharey=False,
    )
    if rows == 1:
        axes = np.array([axes])
    if len(tasks) == 1:
        axes = axes.reshape(rows, 1)

    for col, task in enumerate(tasks):
        for row in range(rows):
            ax = axes[row, col]
            ax.set_yticks([])
            ax.set_ylim(0, 1)
            ax.grid(axis="x", alpha=0.15, linewidth=0.5)
            if row == 0:
                ax.set_title(task, fontsize=13, fontweight="bold")

            if row >= len(results[task]):
                ax.axis("off")
                continue

            episode = results[task][row]
            for item in episode["segments"]:
                ax.broken_barh(
                    [(item["start"], item["end"] - item["start"])],
                    (0.18, 0.64),
                    facecolors=color_for_label(item["label"]),
                    edgecolors="white",
                    linewidth=0.4,
                )
            ax.set_ylabel(f"ep {episode['episode']}", rotation=0, labelpad=28, fontsize=8)
            max_end = max((item["end"] for item in episode["segments"]), default=1)
            ax.set_xlim(0, max_end)
            if row != rows - 1:
                ax.set_xticklabels([])
            else:
                ax.set_xlabel("timestep")

    legend_labels = []
    for episodes in results.values():
        for episode in episodes:
            for item in episode["segments"]:
                if item["label"] not in legend_labels:
                    legend_labels.append(item["label"])
    for label in ["ABSTAIN", "CONFLICT"]:
        if label in legend_labels:
            legend_labels.remove(label)
            legend_labels.append(label)
    handles = [Patch(facecolor=color_for_label(label), label=label) for label in legend_labels]
    fig.legend(handles=handles, loc="lower center", ncol=4, fontsize=8, frameon=False)
    fig.suptitle(title, fontsize=14, y=0.995)
    fig.tight_layout(rect=(0.03, 0.08, 1.0, 0.965))
    output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output, dpi=220)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-dir", type=Path, default=DEFAULT_RUN_DIR)
    parser.add_argument("--lf-file", type=Path, default=None)
    parser.add_argument("--tasks", nargs="+", default=["3m", "5m", "10m"])
    parser.add_argument("--quality", default="expert")
    parser.add_argument("--episodes-per-task", type=int, default=10)
    parser.add_argument("--segment-len", type=int, default=5)
    parser.add_argument("--min-valid-steps", type=int, default=2)
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--skill-set", default="marine_skills_5")
    parser.add_argument("--output", type=Path, default=None)
    parser.add_argument("--summary-output", type=Path, default=None)
    args = parser.parse_args()

    lf_file = args.lf_file or (args.run_dir / "label_functions_temp.py")
    output = args.output or (args.run_dir / "lf_episode_label_timeline.png")
    summary_output = args.summary_output or (args.run_dir / "lf_episode_label_timeline_summary.json")

    module = import_label_module(lf_file)
    if args.skill_set not in module.SKILL_SETS:
        raise ValueError(f"Unknown skill set {args.skill_set} in {lf_file}")

    results = {}
    total_counts = Counter()
    task_counts = defaultdict(Counter)

    for task_index, task in enumerate(args.tasks):
        h5_path = find_dataset_file(task, args.quality)
        episode_ids = sample_episode_ids(
            h5_path,
            args.episodes_per_task,
            args.seed + task_index * 1009,
        )
        results[task] = []
        for episode_id in episode_ids:
            segments = label_episode_segments(
                h5_path=h5_path,
                episode_id=episode_id,
                segment_len=args.segment_len,
                min_valid_steps=args.min_valid_steps,
                module=module,
                skill_set=args.skill_set,
            )
            for item in segments:
                total_counts[item["label"]] += 1
                task_counts[task][item["label"]] += 1
            results[task].append(
                {
                    "dataset": str(h5_path),
                    "episode": int(episode_id),
                    "segments": segments,
                }
            )

    title = f"Final LF labels on sampled episodes ({args.skill_set}, segment_len={args.segment_len})"
    plot_episode_labels(results, output, title)

    summary = {
        "lf_file": str(lf_file),
        "output": str(output),
        "tasks": args.tasks,
        "episodes_per_task": args.episodes_per_task,
        "segment_len": args.segment_len,
        "seed": args.seed,
        "total_counts": dict(total_counts),
        "task_counts": {task: dict(counts) for task, counts in task_counts.items()},
        "sampled_episodes": {
            task: [episode["episode"] for episode in episodes]
            for task, episodes in results.items()
        },
    }
    summary_output.write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2, ensure_ascii=False))
    print(f"Figure: {output}")
    print(f"Summary: {summary_output}")


if __name__ == "__main__":
    main()
