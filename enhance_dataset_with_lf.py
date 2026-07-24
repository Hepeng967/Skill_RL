#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""Enhance ODIS/SMAC HDF5 datasets with LF skill annotations.

The script copies source HDF5 files and adds:
  - skill_embedding: [episodes, max_t, embedding_dim], float32
  - skill_flag:      [episodes, max_t, 1], int64
  - skill_id:        [episodes, max_t, 1], int64, diagnostic label id

By default each LF task writes into its own namespace under dataset_enhancement,
because some raw datasets (for example 3m/expert) can be covered by multiple
task-level LF sets.
"""

from __future__ import annotations

import argparse
import datetime as dt
import hashlib
import importlib.util
import json
import re
import shutil
import sys
import time
from collections import Counter
from pathlib import Path
from typing import Iterable

import h5py
import numpy as np


CODE_ROOT = Path(__file__).resolve().parent
SKILL_DIR = CODE_ROOT / "skill"
DATASET_ROOT = CODE_ROOT / "dataset"
DEFAULT_OUTPUT_ROOT = CODE_ROOT / "dataset_enhancement"
DEFAULT_LF_RUNS_ROOT = SKILL_DIR / "Label_function_v3/runs"

sys.path.insert(0, str(SKILL_DIR))

from segment_stats_calculate import compute_segment_stats, infer_map_spec  # noqa: E402


QUALITY_ALIASES = {
    "medium_expert": "medium-expert",
}


SPECIAL_LABELS = ["ABSTAIN", "CONFLICT"]


def parse_task_config(path: Path) -> tuple[str, list[str], dict[str, str]]:
    text = path.read_text(encoding="utf-8")
    task_match = re.search(r'^task:\s*"?([^"\n]+)"?', text, re.M)
    task_name = task_match.group(1).strip() if task_match else path.stem

    tasks_match = re.search(r"pretrain_tasks:\s*\[([^\]]+)\]", text)
    if not tasks_match:
        raise ValueError(f"Cannot parse pretrain_tasks from {path}")
    tasks = [item.strip().strip("\"'") for item in tasks_match.group(1).split(",") if item.strip()]

    quality_block = re.search(r"pretrain_tasks_data_quality:\s*\{(.*?)\}", text, re.S)
    qualities: dict[str, str] = {}
    if quality_block:
        for key, value in re.findall(r'"?([A-Za-z0-9_]+)"?\s*:\s*"([^"]+)"', quality_block.group(1)):
            qualities[key] = QUALITY_ALIASES.get(value, value)
    return task_name, tasks, qualities


def import_label_module(path: Path):
    spec = importlib.util.spec_from_file_location(f"lf_module_{abs(hash(str(path)))}", path)
    if spec is None or spec.loader is None:
        raise ImportError(f"Cannot import LF module from {path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    for attr in ["evaluate_segment", "SKILL_SETS"]:
        if not hasattr(module, attr):
            raise AttributeError(f"{path} must define {attr}")
    return module


def discover_lf_runs(lf_runs_root: Path, lf_filename: str) -> list[dict]:
    runs = []
    for config_path in sorted(lf_runs_root.glob("*/run_config.json")):
        run_dir = config_path.parent
        lf_path = run_dir / lf_filename
        if not lf_path.exists():
            continue
        config = json.loads(config_path.read_text(encoding="utf-8"))
        task_config = Path(config["task_config"])
        lf_task_name, maps, qualities = parse_task_config(task_config)
        runs.append(
            {
                "run_dir": run_dir,
                "lf_path": lf_path,
                "run_config": config,
                "task_config": task_config,
                "lf_task_name": lf_task_name,
                "maps": maps,
                "qualities": qualities,
                "skill_set": config.get("skill_set", "marine_skills_5"),
                "segment_len": int(config.get("segment_len", 5)),
            }
        )
    return runs


def find_h5_files(dataset_root: Path, task: str, quality: str) -> list[Path]:
    root = dataset_root / task / quality
    return sorted(root.glob("*/part_*.h5"))


def expand_quality(quality: str) -> list[str]:
    if quality == "medium-expert":
        return ["medium", "expert"]
    return [quality]


def copy_h5_with_attrs(src: Path, dst: Path, overwrite: bool):
    if dst.exists():
        if not overwrite:
            raise FileExistsError(f"Output already exists: {dst}")
        dst.unlink()
    dst.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(src, dst)


def valid_episode_length(filled_ep: np.ndarray | None, total_steps: int) -> int:
    if filled_ep is None:
        return total_steps
    valid_steps = np.flatnonzero(filled_ep[:, 0] > 0.5)
    return int(valid_steps[-1] + 1) if valid_steps.size else 0


def hash_embedding(text: str, dim: int) -> np.ndarray:
    values = np.zeros(dim, dtype=np.float32)
    for i in range(dim):
        digest = hashlib.blake2b(f"{text}:{i}".encode("utf-8"), digest_size=4).digest()
        raw = int.from_bytes(digest, "little", signed=False)
        values[i] = (raw / 2**32) * 2.0 - 1.0
    norm = float(np.linalg.norm(values))
    if norm > 0:
        values /= norm
    return values


def onehot_embedding(label: str, labels: list[str]) -> np.ndarray:
    values = np.zeros(len(labels), dtype=np.float32)
    values[labels.index(label)] = 1.0
    return values


def label_to_text(label: str) -> str:
    if label == "ABSTAIN":
        return "abstain no skill matched"
    if label == "CONFLICT":
        return "conflict multiple skills matched"
    return label.lower().replace("_", " ")


def t5_embedding_table(labels: list[str], model_name: str, device: str) -> tuple[dict[str, np.ndarray], int]:
    try:
        import torch
        from transformers import AutoTokenizer, T5EncoderModel
    except Exception as exc:
        raise ImportError(
            "T5 embedding requires torch and transformers in the active environment. "
            "Use --embedding-backend hash or --embedding-backend onehot if you do not want to load a model."
        ) from exc

    if device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"

    print(f"[embedding] loading T5 encoder model={model_name} device={device}", flush=True)
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    model = T5EncoderModel.from_pretrained(model_name).to(device)
    model.eval()

    texts = [label_to_text(label) for label in labels]
    with torch.no_grad():
        batch = tokenizer(texts, return_tensors="pt", padding=True, truncation=True)
        batch = {key: value.to(device) for key, value in batch.items()}
        output = model(**batch)
        hidden = output.last_hidden_state
        mask = batch["attention_mask"].unsqueeze(-1).float()
        pooled = (hidden * mask).sum(dim=1) / mask.sum(dim=1).clamp(min=1.0)
        pooled = torch.nn.functional.normalize(pooled, p=2, dim=1)
    arr = pooled.detach().cpu().numpy().astype(np.float32)
    print(f"[embedding] T5 embedding ready labels={len(labels)} dim={arr.shape[1]}", flush=True)
    return {label: arr[i] for i, label in enumerate(labels)}, int(arr.shape[1])


def build_embedding_table(
    labels: list[str],
    backend: str,
    embedding_dim: int,
    t5_model: str,
    t5_device: str,
) -> tuple[dict[str, np.ndarray], int]:
    if backend == "onehot":
        dim = len(labels)
        return {label: onehot_embedding(label, labels) for label in labels}, dim
    if backend == "hash":
        return {label: hash_embedding(label, embedding_dim) for label in labels}, embedding_dim
    if backend == "t5":
        return t5_embedding_table(labels, t5_model, t5_device)
    raise ValueError(f"Unsupported embedding backend: {backend}")


def progress_bar(done: int, total: int, width: int = 28) -> str:
    total = max(total, 1)
    done = min(max(done, 0), total)
    filled = int(round(width * done / total))
    return "[" + "#" * filled + "-" * (width - filled) + f"] {done}/{total} ({done / total:.1%})"


def classify_segment(module, segment: dict, skill_set: str) -> tuple[str, list[str]]:
    matches = module.evaluate_segment(segment, skill_set)
    if len(matches) == 1:
        return matches[0]["label"], [matches[0]["label"]]
    if len(matches) == 0:
        return "ABSTAIN", []
    return "CONFLICT", [item["label"] for item in matches]


def annotate_h5_file(
    *,
    h5_path: Path,
    output_path: Path,
    module,
    skill_set: str,
    segment_len: int,
    min_valid_steps: int,
    labels: list[str],
    embedding_table: dict[str, np.ndarray],
    label_to_id: dict[str, int],
    lf_metadata: dict,
    overwrite: bool,
    chunk_episodes: int,
    file_index: int,
    total_files: int,
    progress_every: int,
) -> dict:
    copy_h5_with_attrs(h5_path, output_path, overwrite=overwrite)
    counts = Counter()
    switch_count = 0

    with h5py.File(output_path, "a") as f:
        states = f["state"]
        obs = f["obs"]
        actions = f["actions"]
        filled = f["filled"] if "filled" in f else None
        avail_actions = f["avail_actions"] if "avail_actions" in f else None

        episodes, max_t = states.shape[0], states.shape[1]
        embedding_dim = len(next(iter(embedding_table.values())))
        spec = infer_map_spec(h5_path)

        for key in ["skill_embedding", "skill_flag", "skill_id"]:
            if key in f:
                del f[key]
        skill_embedding = f.create_dataset(
            "skill_embedding",
            shape=(episodes, max_t, embedding_dim),
            dtype="float32",
            chunks=(min(chunk_episodes, episodes), max_t, embedding_dim),
            compression="gzip",
            compression_opts=4,
        )
        skill_flag = f.create_dataset(
            "skill_flag",
            shape=(episodes, max_t, 1),
            dtype="int64",
            chunks=(min(chunk_episodes, episodes), max_t, 1),
            compression="gzip",
            compression_opts=4,
        )
        skill_id = f.create_dataset(
            "skill_id",
            shape=(episodes, max_t, 1),
            dtype="int64",
            chunks=(min(chunk_episodes, episodes), max_t, 1),
            compression="gzip",
            compression_opts=4,
        )

        started = time.time()
        for ep in range(episodes):
            ep_filled = filled[ep] if filled is not None else None
            last_valid = valid_episode_length(ep_filled, max_t)
            ep_labels = np.full(max_t, "ABSTAIN", dtype=object)

            for start in range(0, last_valid, segment_len):
                end = min(start + segment_len, last_valid)
                if end - start < min_valid_steps:
                    continue

                filled_seg = ep_filled[start:end] if ep_filled is not None else None
                if filled_seg is None:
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
                segment = {
                    "map": spec.name,
                    "task_type": spec.task_type,
                    "file": str(h5_path),
                    "episode": int(ep),
                    "start": int(start),
                    "end": int(end),
                    "segment_len": int(end - start),
                    "stats": stats,
                }
                label, _ = classify_segment(module, segment, skill_set)
                ep_labels[start:end] = label
                counts[label] += 1

            emb_arr = np.zeros((max_t, embedding_dim), dtype=np.float32)
            flag_arr = np.zeros((max_t, 1), dtype=np.int64)
            id_arr = np.full((max_t, 1), label_to_id["ABSTAIN"], dtype=np.int64)
            prev_label = None
            for t in range(max_t):
                valid = True if ep_filled is None else bool(ep_filled[t, 0] > 0.5)
                label = str(ep_labels[t]) if valid else "ABSTAIN"
                emb_arr[t] = embedding_table[label]
                id_arr[t, 0] = label_to_id[label]
                if valid and label != prev_label:
                    flag_arr[t, 0] = 1
                    switch_count += 1
                prev_label = label if valid else prev_label

            skill_embedding[ep] = emb_arr
            skill_flag[ep] = flag_arr
            skill_id[ep] = id_arr

            if progress_every > 0 and (
                (ep + 1) == 1
                or (ep + 1) % progress_every == 0
                or (ep + 1) == episodes
            ):
                elapsed = time.time() - started
                rate = (ep + 1) / elapsed if elapsed > 0 else 0.0
                print(
                    f"[file {file_index}/{total_files}] {h5_path.name} "
                    f"{progress_bar(ep + 1, episodes)} {rate:.1f} ep/s",
                    flush=True,
                )

        f.attrs["enhanced_by_lf_path"] = str(lf_metadata["lf_path"])
        f.attrs["enhanced_by_lf_run_dir"] = str(lf_metadata["run_dir"])
        f.attrs["enhanced_by_task_config"] = str(lf_metadata["task_config"])
        f.attrs["enhanced_source_dataset_path"] = str(h5_path)
        f.attrs["enhanced_lf_task_name"] = lf_metadata["lf_task_name"]
        f.attrs["enhanced_skill_set"] = skill_set
        f.attrs["enhanced_segment_len"] = int(segment_len)
        f.attrs["enhanced_label_names_json"] = json.dumps(labels, ensure_ascii=False)
        f.attrs["enhanced_label_to_id_json"] = json.dumps(label_to_id, ensure_ascii=False)
        f.attrs["enhanced_embedding_backend"] = lf_metadata["embedding_backend"]
        f.attrs["enhanced_embedding_dim"] = int(lf_metadata["embedding_dim"])
        f.attrs["enhanced_created_utc"] = dt.datetime.utcnow().isoformat(timespec="seconds") + "Z"

    total_segments = sum(counts.values())
    return {
        "source_h5": str(h5_path),
        "output_h5": str(output_path),
        "episodes": int(episodes),
        "max_t": int(max_t),
        "segment_len": int(segment_len),
        "label_counts": dict(counts),
        "segment_count": int(total_segments),
        "switch_count": int(switch_count),
    }


def write_structure_doc(output_root: Path, manifest: dict):
    lines = [
        "# Enhanced ODIS Dataset Structure",
        "",
        "This directory mirrors the original dataset under each LF task namespace:",
        "",
        "```text",
        "dataset_enhancement/",
        "  <lf_task_name>/",
        "    <map>/",
        "      <quality>/",
        "        <run_name>/",
        "          part_*.h5",
        "```",
        "",
        "Each enhanced HDF5 file keeps all original datasets and adds:",
        "",
        "| Field | Shape | Dtype | Description |",
        "|---|---|---|---|",
        "| `skill_embedding` | `[episodes, max_t, embedding_dim]` | `float32` | Skill-name embedding assigned by LF segment label. |",
        "| `skill_flag` | `[episodes, max_t, 1]` | `int64` | 1 when the current valid timestep starts a new skill segment, else 0. |",
        "| `skill_id` | `[episodes, max_t, 1]` | `int64` | Diagnostic integer id for the assigned skill label. |",
        "",
        "Special labels:",
        "",
        "- `ABSTAIN`: no LF matched the segment.",
        "- `CONFLICT`: more than one LF matched the segment.",
        "",
        "HDF5 attributes include LF provenance:",
        "",
        "- `enhanced_by_lf_path`",
        "- `enhanced_by_lf_run_dir`",
        "- `enhanced_by_task_config`",
        "- `enhanced_lf_task_name`",
        "- `enhanced_skill_set`",
        "- `enhanced_segment_len`",
        "- `enhanced_label_names_json`",
        "- `enhanced_label_to_id_json`",
        "",
        "## Manifest Summary",
        "",
        f"- Created UTC: `{manifest['created_utc']}`",
        f"- Embedding backend: `{manifest['embedding_backend']}`",
        f"- Embedding dim: `{manifest['embedding_dim']}`",
        f"- T5 model: `{manifest.get('t5_model')}`",
        f"- T5 device: `{manifest.get('t5_device')}`",
        f"- Source dataset root: `{manifest['dataset_root']}`",
        "",
        "## LF Runs",
        "",
    ]
    for item in manifest["lf_runs"]:
        lines.extend(
            [
                f"### {item['lf_task_name']}",
                "",
                f"- LF path: `{item['lf_path']}`",
                f"- Run dir: `{item['run_dir']}`",
                f"- Task config: `{item['task_config']}`",
                f"- Maps: `{', '.join(item['maps'])}`",
                f"- Qualities: `{json.dumps(item['qualities'], ensure_ascii=False)}`",
                "",
            ]
        )
    lines.append("## Enhanced Files")
    lines.append("")
    for item in manifest["files"]:
        lines.extend(
            [
                f"- `{item['output_h5']}`",
                f"  - source: `{item['source_h5']}`",
                f"  - lf: `{item['lf_path']}`",
                f"  - counts: `{json.dumps(item['label_counts'], ensure_ascii=False)}`",
            ]
        )
    (output_root / "dataset_structure.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--lf-runs-root", type=Path, default=DEFAULT_LF_RUNS_ROOT)
    parser.add_argument("--dataset-root", type=Path, default=DATASET_ROOT)
    parser.add_argument("--output-root", type=Path, default=DEFAULT_OUTPUT_ROOT)
    parser.add_argument("--lf-filename", default="label_functions_temp.py")
    parser.add_argument("--embedding-backend", choices=["t5", "hash", "onehot"], default="t5")
    parser.add_argument("--embedding-dim", type=int, default=32)
    parser.add_argument("--t5-model", default="t5-small")
    parser.add_argument("--t5-device", default="auto", help="auto, cpu, cuda, cuda:0, ...")
    parser.add_argument("--min-valid-steps", type=int, default=2)
    parser.add_argument("--chunk-episodes", type=int, default=32)
    parser.add_argument("--progress-every", type=int, default=50, help="Print episode progress every N episodes per file.")
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--limit-files", type=int, default=0, help="Debug only: limit number of H5 files processed.")
    args = parser.parse_args()

    runs = discover_lf_runs(args.lf_runs_root, args.lf_filename)
    if not runs:
        raise FileNotFoundError(f"No LF runs found under {args.lf_runs_root}")

    args.output_root.mkdir(parents=True, exist_ok=True)
    manifest = {
        "created_utc": dt.datetime.utcnow().isoformat(timespec="seconds") + "Z",
        "dataset_root": str(args.dataset_root),
        "output_root": str(args.output_root),
        "lf_runs_root": str(args.lf_runs_root),
        "lf_filename": args.lf_filename,
        "embedding_backend": args.embedding_backend,
        "t5_model": args.t5_model if args.embedding_backend == "t5" else None,
        "t5_device": args.t5_device if args.embedding_backend == "t5" else None,
        "embedding_dim": None,
        "lf_runs": [],
        "files": [],
    }

    work_items = []
    for run in runs:
        for task in run["maps"]:
            quality = run["qualities"].get(task, "expert")
            for expanded_quality in expand_quality(quality):
                for h5_path in find_h5_files(args.dataset_root, task, expanded_quality):
                    work_items.append((run, task, expanded_quality, h5_path))
    total_files = len(work_items)
    print(f"[plan] LF runs={len(runs)} H5 files={total_files} output={args.output_root}", flush=True)

    processed_files = 0
    for run in runs:
        module = import_label_module(run["lf_path"])
        skill_labels = list(module.SKILL_SETS[run["skill_set"]])
        labels = skill_labels + SPECIAL_LABELS
        embedding_table, actual_dim = build_embedding_table(
            labels,
            args.embedding_backend,
            args.embedding_dim,
            args.t5_model,
            args.t5_device,
        )
        label_to_id = {label: idx for idx, label in enumerate(labels)}
        run["embedding_backend"] = args.embedding_backend
        run["embedding_dim"] = actual_dim
        manifest["embedding_dim"] = actual_dim
        manifest["lf_runs"].append(
            {
                "lf_task_name": run["lf_task_name"],
                "lf_path": str(run["lf_path"]),
                "run_dir": str(run["run_dir"]),
                "task_config": str(run["task_config"]),
                "maps": run["maps"],
                "qualities": run["qualities"],
                "skill_set": run["skill_set"],
                "segment_len": run["segment_len"],
            }
        )

        for task in run["maps"]:
            quality = run["qualities"].get(task, "expert")
            for expanded_quality in expand_quality(quality):
                for h5_path in find_h5_files(args.dataset_root, task, expanded_quality):
                    rel = h5_path.relative_to(args.dataset_root)
                    output_path = args.output_root / run["lf_task_name"] / rel
                    print(
                        f"[enhance {processed_files + 1}/{total_files}] {h5_path} -> {output_path}",
                        flush=True,
                    )
                    summary = annotate_h5_file(
                        h5_path=h5_path,
                        output_path=output_path,
                        module=module,
                        skill_set=run["skill_set"],
                        segment_len=run["segment_len"],
                        min_valid_steps=args.min_valid_steps,
                        labels=labels,
                        embedding_table=embedding_table,
                        label_to_id=label_to_id,
                        lf_metadata=run,
                        overwrite=args.overwrite,
                        chunk_episodes=args.chunk_episodes,
                        file_index=processed_files + 1,
                        total_files=total_files,
                        progress_every=args.progress_every,
                    )
                    summary["lf_task_name"] = run["lf_task_name"]
                    summary["lf_path"] = str(run["lf_path"])
                    summary["task_config"] = str(run["task_config"])
                    manifest["files"].append(summary)
                    processed_files += 1
                    if args.limit_files and processed_files >= args.limit_files:
                        manifest_path = args.output_root / "enhancement_manifest.json"
                        manifest_path.write_text(json.dumps(manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
                        write_structure_doc(args.output_root, manifest)
                        print(f"Manifest: {manifest_path}")
                        return

    manifest_path = args.output_root / "enhancement_manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    write_structure_doc(args.output_root, manifest)
    print(f"Manifest: {manifest_path}")
    print(f"Structure doc: {args.output_root / 'dataset_structure.md'}")


if __name__ == "__main__":
    main()
