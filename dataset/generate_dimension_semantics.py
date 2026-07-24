#!/usr/bin/env python3
"""Generate dimension semantics for the local SMAC offline dataset."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import h5py


DATASET_ROOT = Path(__file__).resolve().parent
OUT_JSON = DATASET_ROOT / "dimension_semantics.json"
OUT_MD = DATASET_ROOT / "dimension_semantics.md"
SMAC_SOURCE_ROOT = Path("/home/hp/smac")
STARCRAFT2_SOURCE = SMAC_SOURCE_ROOT / "smac/env/starcraft2/starcraft2.py"

if SMAC_SOURCE_ROOT.exists():
    sys.path.insert(0, str(SMAC_SOURCE_ROOT))

try:
    from smac.env.starcraft2.maps import get_map_params
except Exception:  # pragma: no cover - fallback for non-SMAC environments
    get_map_params = None


ACTION_NAMES = {
    0: "no-op; usually only available for dead units",
    1: "stop",
    2: "move_north",
    3: "move_south",
    4: "move_east",
    5: "move_west",
}


TASK_DESCRIPTIONS = {
    "3m": "3 allied Marines vs 3 enemy Marines",
    "5m": "5 allied Marines vs 5 enemy Marines",
    "8m": "8 allied Marines vs 8 enemy Marines",
    "10m": "10 allied Marines vs 10 enemy Marines",
    "5m_vs_6m": "5 allied Marines vs 6 enemy Marines",
    "9m_vs_10m": "9 allied Marines vs 10 enemy Marines",
    "2s3z": "2 allied Stalkers and 3 allied Zealots vs 2 enemy Stalkers and 3 enemy Zealots",
    "2s4z": "2 allied Stalkers and 4 allied Zealots vs 2 enemy Stalkers and 4 enemy Zealots",
    "3s5z": "3 allied Stalkers and 5 allied Zealots vs 3 enemy Stalkers and 5 enemy Zealots",
}


def first_h5_for_task(task_dir: Path) -> Path | None:
    files = sorted(task_dir.glob("*/*/part_0.h5"))
    return files[0] if files else None


def get_official_map_params(task: str) -> dict:
    if get_map_params is None:
        return {}
    return dict(get_map_params(task))


def infer_unit_encoding(task: str, map_params: dict) -> dict:
    """Return the encoding implied by SMAC map params."""
    a_race = map_params.get("a_race")
    b_race = map_params.get("b_race")
    unit_type_bits = int(map_params.get("unit_type_bits", 0))
    map_type = map_params.get("map_type", "")
    if not map_params and "s" in task and "z" in task:
        a_race = b_race = "P"
        unit_type_bits = 2
        map_type = "stalkers_and_zealots"

    unit_type_meanings = {}
    if map_type == "stalkers_and_zealots" and unit_type_bits == 2:
        unit_type_meanings = {
            "type_0": "Zealot unit-type bit",
            "type_1": "Stalker unit-type bit",
        }

    return {
        "shield_bits_ally": 1 if a_race == "P" else 0,
        "shield_bits_enemy": 1 if b_race == "P" else 0,
        "unit_type_bits": unit_type_bits,
        "map_type": map_type,
        "unit_type_meanings": unit_type_meanings,
    }


def append_feature(features: list[dict], index: int, name: str, meaning: str, group: str):
    features.append(
        {
            "index": index,
            "name": name,
            "group": group,
            "meaning": meaning,
        }
    )


def build_action_semantics(n_actions: int) -> list[dict]:
    actions = []
    for action_id in range(n_actions):
        if action_id in ACTION_NAMES:
            meaning = ACTION_NAMES[action_id]
            name = ACTION_NAMES[action_id].split(";")[0]
        else:
            enemy_id = action_id - 6
            name = f"attack_enemy_{enemy_id}"
            meaning = f"attack enemy unit {enemy_id}"
        actions.append({"id": action_id, "name": name, "meaning": meaning})
    return actions


def build_obs_semantics(
    n_agents: int,
    n_enemies: int,
    obs_dim: int,
    unit_encoding: dict,
) -> tuple[list[dict], dict]:
    features: list[dict] = []
    idx = 0
    shield_bits_ally = unit_encoding["shield_bits_ally"]
    shield_bits_enemy = unit_encoding["shield_bits_enemy"]
    unit_type_bits = unit_encoding["unit_type_bits"]
    unit_type_meanings = unit_encoding["unit_type_meanings"]

    for name in ["move_north", "move_south", "move_east", "move_west"]:
        append_feature(
            features,
            idx,
            name,
            "whether this movement direction is currently available for this observing agent",
            "move_feats",
        )
        idx += 1

    enemy_fields = [
        ("available", "whether the corresponding attack action is currently available for this agent, i.e. the enemy is alive and in shooting range"),
        ("distance", "normalized distance from this agent to the enemy"),
        ("rel_x", "enemy x position relative to this agent, normalized by sight range"),
        ("rel_y", "enemy y position relative to this agent, normalized by sight range"),
        ("health", "enemy health fraction"),
    ]
    if shield_bits_enemy:
        enemy_fields.append(("shield", "enemy shield fraction"))
    enemy_fields.extend(
        (f"type_{i}", f"enemy {unit_type_meanings.get(f'type_{i}', f'unit type bit {i}')}")
        for i in range(unit_type_bits)
    )

    enemy_start = idx
    for enemy_id in range(n_enemies):
        for field, meaning in enemy_fields:
            append_feature(
                features,
                idx,
                f"enemy_{enemy_id}_{field}",
                meaning,
                "enemy_feats",
            )
            idx += 1
    enemy_end = idx

    ally_fields = [
        ("visible", "whether this other allied unit is visible to the observing agent"),
        ("distance", "normalized distance from this agent to the ally"),
        ("rel_x", "ally x position relative to this agent, normalized by sight range"),
        ("rel_y", "ally y position relative to this agent, normalized by sight range"),
        ("health", "ally health fraction"),
    ]
    if shield_bits_ally:
        ally_fields.append(("shield", "ally shield fraction"))
    ally_fields.extend(
        (f"type_{i}", f"ally {unit_type_meanings.get(f'type_{i}', f'unit type bit {i}')}")
        for i in range(unit_type_bits)
    )

    ally_start = idx
    for ally_slot in range(n_agents - 1):
        for field, meaning in ally_fields:
            append_feature(
                features,
                idx,
                f"ally_slot_{ally_slot}_{field}",
                meaning,
                "ally_feats",
            )
            idx += 1
    ally_end = idx

    own_start = idx
    append_feature(features, idx, "own_health", "this agent's health fraction", "own_feats")
    idx += 1
    if shield_bits_ally:
        append_feature(features, idx, "own_shield", "this agent's shield fraction", "own_feats")
        idx += 1
    for type_id in range(unit_type_bits):
        append_feature(
            features,
            idx,
            f"own_type_{type_id}",
            f"this agent's {unit_type_meanings.get(f'type_{type_id}', f'unit type bit {type_id}')}",
            "own_feats",
        )
        idx += 1
    own_end = idx

    if idx != obs_dim:
        raise ValueError(f"obs_dim mismatch: inferred {idx}, dataset has {obs_dim}")

    ranges = {
        "move_feats": {"range": [0, 4], "dim": 4},
        "enemy_feats": {
            "range": [enemy_start, enemy_end],
            "dim": enemy_end - enemy_start,
            "per_enemy_dim": len(enemy_fields),
        },
        "ally_feats": {
            "range": [ally_start, ally_end],
            "dim": ally_end - ally_start,
            "per_ally_dim": len(ally_fields),
        },
        "own_feats": {"range": [own_start, own_end], "dim": own_end - own_start},
    }
    return features, ranges


def build_state_semantics(
    n_agents: int,
    n_enemies: int,
    n_actions: int,
    state_dim: int,
    unit_encoding: dict,
) -> tuple[list[dict], dict]:
    features: list[dict] = []
    idx = 0
    shield_bits_ally = unit_encoding["shield_bits_ally"]
    shield_bits_enemy = unit_encoding["shield_bits_enemy"]
    unit_type_bits = unit_encoding["unit_type_bits"]
    unit_type_meanings = unit_encoding["unit_type_meanings"]

    ally_fields = [
        ("health", "ally health fraction"),
        ("weapon_cooldown", "ally weapon cooldown / energy-like combat feature"),
        ("rel_x", "ally x position relative to map center, normalized by max map x distance"),
        ("rel_y", "ally y position relative to map center, normalized by max map y distance"),
    ]
    if shield_bits_ally:
        ally_fields.append(("shield", "ally shield fraction"))
    ally_fields.extend(
        (f"type_{i}", f"ally {unit_type_meanings.get(f'type_{i}', f'unit type bit {i}')}")
        for i in range(unit_type_bits)
    )

    ally_start = idx
    for ally_id in range(n_agents):
        for field, meaning in ally_fields:
            append_feature(features, idx, f"ally_{ally_id}_{field}", meaning, "ally_state")
            idx += 1
    ally_end = idx

    enemy_fields = [
        ("health", "enemy health fraction"),
        ("rel_x", "enemy x position relative to map center, normalized by max map x distance"),
        ("rel_y", "enemy y position relative to map center, normalized by max map y distance"),
    ]
    if shield_bits_enemy:
        enemy_fields.append(("shield", "enemy shield fraction"))
    enemy_fields.extend(
        (f"type_{i}", f"enemy {unit_type_meanings.get(f'type_{i}', f'unit type bit {i}')}")
        for i in range(unit_type_bits)
    )

    enemy_start = idx
    for enemy_id in range(n_enemies):
        for field, meaning in enemy_fields:
            append_feature(features, idx, f"enemy_{enemy_id}_{field}", meaning, "enemy_state")
            idx += 1
    enemy_end = idx

    last_action_start = idx
    for ally_id in range(n_agents):
        for action_id in range(n_actions):
            append_feature(
                features,
                idx,
                f"ally_{ally_id}_last_action_{action_id}",
                f"one-hot previous action of ally {ally_id}: action {action_id}",
                "last_action_state",
            )
            idx += 1
    last_action_end = idx

    if idx != state_dim:
        raise ValueError(f"state_dim mismatch: inferred {idx}, dataset has {state_dim}")

    ranges = {
        "ally_state": {
            "range": [ally_start, ally_end],
            "dim": ally_end - ally_start,
            "per_ally_dim": len(ally_fields),
        },
        "enemy_state": {
            "range": [enemy_start, enemy_end],
            "dim": enemy_end - enemy_start,
            "per_enemy_dim": len(enemy_fields),
        },
        "last_action_state": {
            "range": [last_action_start, last_action_end],
            "dim": last_action_end - last_action_start,
            "per_ally_dim": n_actions,
        },
    }
    return features, ranges


def build_semantics() -> dict:
    tasks = {}
    for task_dir in sorted(p for p in DATASET_ROOT.iterdir() if p.is_dir()):
        h5_path = first_h5_for_task(task_dir)
        if h5_path is None:
            continue

        with h5py.File(h5_path, "r") as f:
            _, max_t, n_agents, obs_dim = f["obs"].shape
            state_dim = f["state"].shape[-1]
            n_actions = f["actions_onehot"].shape[-1]

        task = task_dir.name
        n_enemies = n_actions - 6
        map_params = get_official_map_params(task)
        unit_encoding = infer_unit_encoding(task, map_params)

        expected_n_agents = map_params.get("n_agents", n_agents)
        expected_n_enemies = map_params.get("n_enemies", n_enemies)
        expected_n_actions = 6 + expected_n_enemies
        if (n_agents, n_enemies, n_actions) != (
            expected_n_agents,
            expected_n_enemies,
            expected_n_actions,
        ):
            raise ValueError(
                f"{task} shape mismatch against SMAC map params: "
                f"dataset={(n_agents, n_enemies, n_actions)}, "
                f"smac={(expected_n_agents, expected_n_enemies, expected_n_actions)}"
            )

        obs_features, obs_ranges = build_obs_semantics(
            n_agents,
            n_enemies,
            obs_dim,
            unit_encoding,
        )
        state_features, state_ranges = build_state_semantics(
            n_agents,
            n_enemies,
            n_actions,
            state_dim,
            unit_encoding,
        )

        tasks[task] = {
            "description": TASK_DESCRIPTIONS.get(task, task),
            "source_file_used_for_shape": str(h5_path.relative_to(DATASET_ROOT)),
            "n_agents": n_agents,
            "n_enemies": n_enemies,
            "n_actions": n_actions,
            "max_t": max_t,
            "obs_dim": obs_dim,
            "state_dim": state_dim,
            "unit_encoding": {
                "shield_bits_ally": unit_encoding["shield_bits_ally"],
                "shield_bits_enemy": unit_encoding["shield_bits_enemy"],
                "unit_type_bits": unit_encoding["unit_type_bits"],
                "map_type": unit_encoding["map_type"],
                "unit_type_meanings": unit_encoding["unit_type_meanings"],
            },
            "smac_map_params": map_params,
            "action_semantics": build_action_semantics(n_actions),
            "obs_ranges": obs_ranges,
            "obs_feature_names": [feature["name"] for feature in obs_features],
            "obs_features": obs_features,
            "state_ranges": state_ranges,
            "state_feature_names": [feature["name"] for feature in state_features],
            "state_features": state_features,
        }
    return {
        "dataset_root": str(DATASET_ROOT),
        "verified_against": {
            "starcraft2_source": str(STARCRAFT2_SOURCE),
            "map_params_source": str(SMAC_SOURCE_ROOT / "smac/env/starcraft2/maps/smac_maps.py"),
        },
        "assumptions": {
            "obs_config": {
                "obs_all_health": True,
                "obs_own_health": True,
                "obs_last_action": False,
                "obs_pathing_grid": False,
                "obs_terrain_height": False,
                "obs_timestep_number": False,
            },
            "state_config": {
                "state_last_action": True,
                "state_timestep_number": False,
            },
            "orders": {
                "obs": "move_feats, enemy_feats, ally_feats, own_feats",
                "state": "ally_state, enemy_state, last_action_state",
                "actions": "0 no-op, 1 stop, 2-5 move, 6+ attack enemy id",
            },
        },
        "tasks": tasks,
    }


def md_table(headers: list[str], rows: list[list[str]]) -> list[str]:
    lines = ["| " + " | ".join(headers) + " |"]
    lines.append("| " + " | ".join("---" for _ in headers) + " |")
    lines.extend("| " + " | ".join(row) + " |" for row in rows)
    return lines


def render_markdown(data: dict) -> str:
    lines = [
        "# SMAC Dataset Dimension Semantics",
        "",
        f"Dataset root: `{data['dataset_root']}`",
        "",
        "This file maps every `obs`, `state`, and `action` dimension in the H5 offline dataset to its SMAC meaning.",
        "",
        f"Verified against SMAC environment source: `{data['verified_against']['starcraft2_source']}`",
        f"Map parameters source: `{data['verified_against']['map_params_source']}`",
        "",
        "## Global Assumptions",
        "",
        "- `obs` order: `move_feats -> enemy_feats -> ally_feats -> own_feats`.",
        "- `state` order: `ally_state -> enemy_state -> last_action_state`.",
        "- `state_last_action=True`; `state_timestep_number=False`.",
        "- `obs_last_action=False`; `obs_pathing_grid=False`; `obs_terrain_height=False`; `obs_timestep_number=False`.",
        "- Index ranges are half-open: `[start, end)`.",
        "- In `obs`, enemy `available` is copied from `avail_actions[6 + enemy_id]`, so it means the corresponding attack action is available, not merely visible.",
        "",
        "## Task Summary",
        "",
    ]
    rows = []
    for task, info in data["tasks"].items():
        rows.append(
            [
                task,
                str(info["n_agents"]),
                str(info["n_enemies"]),
                str(info["n_actions"]),
                str(info["obs_dim"]),
                str(info["state_dim"]),
                info["description"],
            ]
        )
    lines.extend(
        md_table(
            ["task", "n_agents", "n_enemies", "n_actions", "obs_dim", "state_dim", "description"],
            rows,
        )
    )

    for task, info in data["tasks"].items():
        lines.extend(["", f"## {task}", "", info["description"], ""])
        lines.append(f"Shape source: `{info['source_file_used_for_shape']}`")
        lines.append("")

        lines.append("### Action Dimensions")
        lines.append("")
        action_rows = [
            [str(action["id"]), action["name"], action["meaning"]]
            for action in info["action_semantics"]
        ]
        lines.extend(md_table(["action_id", "name", "meaning"], action_rows))
        lines.append("")

        lines.append("### Observation Ranges")
        lines.append("")
        obs_range_rows = [
            [name, str(value["range"]), str(value["dim"]), str(value.get("per_enemy_dim", value.get("per_ally_dim", "")))]
            for name, value in info["obs_ranges"].items()
        ]
        lines.extend(md_table(["component", "range", "dim", "per_entity_dim"], obs_range_rows))
        lines.append("")

        lines.append("Observation feature names by index:")
        lines.append("")
        obs_rows = [
            [str(feature["index"]), feature["name"], feature["group"], feature["meaning"]]
            for feature in info["obs_features"]
        ]
        lines.extend(md_table(["index", "name", "group", "meaning"], obs_rows))
        lines.append("")

        lines.append("### State Ranges")
        lines.append("")
        state_range_rows = [
            [name, str(value["range"]), str(value["dim"]), str(value.get("per_enemy_dim", value.get("per_ally_dim", "")))]
            for name, value in info["state_ranges"].items()
        ]
        lines.extend(md_table(["component", "range", "dim", "per_entity_dim"], state_range_rows))
        lines.append("")

        lines.append("State feature names by index:")
        lines.append("")
        state_rows = [
            [str(feature["index"]), feature["name"], feature["group"], feature["meaning"]]
            for feature in info["state_features"]
        ]
        lines.extend(md_table(["index", "name", "group", "meaning"], state_rows))

    return "\n".join(lines) + "\n"


def main():
    data = build_semantics()
    OUT_JSON.write_text(json.dumps(data, indent=2, ensure_ascii=False), encoding="utf-8")
    OUT_MD.write_text(render_markdown(data), encoding="utf-8")
    print(f"Wrote {OUT_JSON}")
    print(f"Wrote {OUT_MD}")


if __name__ == "__main__":
    main()
