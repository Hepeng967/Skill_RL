#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
Compute fixed-length segment-level statistics for offline SMAC trajectories.

This version does NOT use stride.
It simply splits each episode into consecutive non-overlapping segments:

    [0:segment_len], [segment_len:2*segment_len], ...

Default:
    segment_len = 5

Expected HDF5 keys:
- state:         [episodes, T, state_dim]
- obs:           [episodes, T, n_agents, obs_dim]
- actions:       [episodes, T, n_agents, 1]
- avail_actions: [episodes, T, n_agents, n_actions] optional but recommended
- filled:        [episodes, T, 1]
"""

import argparse
import json
import random
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterable, Optional

import h5py
import numpy as np


EPS = 1e-8

# 按你之前的维度文档：type_0 = zealot, type_1 = stalker
ZEALOT_TYPE_IDX = 0
STALKER_TYPE_IDX = 1


@dataclass
class MapSpec:
    name: str
    task_type: str
    n_agents: int
    n_enemies: int
    n_actions: int
    obs_dim: int
    state_dim: int
    ally_dim: int
    enemy_dim: int
    obs_enemy_dim: int
    obs_ally_dim: int
    obs_own_dim: int


MAP_SPECS: Dict[str, MapSpec] = {
    # Marine maps
    "3m": MapSpec("3m", "marine", 3, 3, 9, 30, 48, 4, 3, 5, 5, 1),
    "5m": MapSpec("5m", "marine", 5, 5, 11, 50, 90, 4, 3, 5, 5, 1),
    "8m": MapSpec("8m", "marine", 8, 8, 14, 80, 168, 4, 3, 5, 5, 1),
    "10m": MapSpec("10m", "marine", 10, 10, 16, 100, 230, 4, 3, 5, 5, 1),
    "5m_vs_6m": MapSpec("5m_vs_6m", "marine", 5, 6, 12, 55, 98, 4, 3, 5, 5, 1),
    "9m_vs_10m": MapSpec("9m_vs_10m", "marine", 9, 10, 16, 95, 210, 4, 3, 5, 5, 1),

    # Stalker-Zealot maps
    "2s3z": MapSpec("2s3z", "stalker_zealot", 5, 5, 11, 80, 120, 7, 6, 8, 8, 4),
    "2s4z": MapSpec("2s4z", "stalker_zealot", 6, 6, 12, 96, 150, 7, 6, 8, 8, 4),
    "3s5z": MapSpec("3s5z", "stalker_zealot", 8, 8, 14, 128, 216, 7, 6, 8, 8, 4),
}


def infer_map_spec(path: Path) -> MapSpec:
    parts = set(path.parts)
    for name, spec in MAP_SPECS.items():
        if name in parts or name in path.name:
            return spec
    raise ValueError(f"Cannot infer map spec from path: {path}")


def get_quality_name(path: Path) -> str:
    for q in ["expert", "medium", "medium-replay", "medium_expert", "medium-expert"]:
        if q in path.parts:
            return q
    return "unknown"


def parse_state(state_seg: np.ndarray, spec: MapSpec) -> Dict[str, np.ndarray]:
    """
    Parse global state.

    Marine:
        ally_state_i  = [health, cooldown, rel_x, rel_y]
        enemy_state_j = [health, rel_x, rel_y]

    Stalker-Zealot:
        ally_state_i  = [health, cooldown, rel_x, rel_y, shield, type_0, type_1]
        enemy_state_j = [health, rel_x, rel_y, shield, type_0, type_1]
    """
    L = state_seg.shape[0]

    ally_size = spec.n_agents * spec.ally_dim
    enemy_size = spec.n_enemies * spec.enemy_dim

    if state_seg.shape[-1] < ally_size + enemy_size:
        raise ValueError(
            f"State dim mismatch for {spec.name}: "
            f"got {state_seg.shape[-1]}, expected at least {ally_size + enemy_size}"
        )

    ally_raw = state_seg[:, :ally_size].reshape(L, spec.n_agents, spec.ally_dim)
    enemy_raw = state_seg[:, ally_size:ally_size + enemy_size].reshape(
        L, spec.n_enemies, spec.enemy_dim
    )

    if spec.task_type == "marine":
        ally_hp = ally_raw[:, :, 0]
        ally_xy = ally_raw[:, :, 2:4]
        ally_eff_hp = ally_hp

        enemy_hp = enemy_raw[:, :, 0]
        enemy_xy = enemy_raw[:, :, 1:3]
        enemy_eff_hp = enemy_hp

        ally_type = None

    else:
        ally_hp = ally_raw[:, :, 0]
        ally_xy = ally_raw[:, :, 2:4]
        ally_shield = ally_raw[:, :, 4]
        ally_eff_hp = ally_hp + ally_shield
        ally_type = ally_raw[:, :, 5:7]

        enemy_hp = enemy_raw[:, :, 0]
        enemy_xy = enemy_raw[:, :, 1:3]
        enemy_shield = enemy_raw[:, :, 3]
        enemy_eff_hp = enemy_hp + enemy_shield

    return {
        "ally_hp": ally_hp,
        "ally_eff_hp": ally_eff_hp,
        "ally_xy": ally_xy,
        "enemy_hp": enemy_hp,
        "enemy_eff_hp": enemy_eff_hp,
        "enemy_xy": enemy_xy,
        "ally_type": ally_type,
    }


def parse_obs(obs_seg: np.ndarray, spec: MapSpec) -> Dict[str, np.ndarray]:
    """
    Parse local observations.

    obs = move_feats -> enemy_feats -> ally_feats -> own_feats

    Marine enemy_feat:
        [available, distance, rel_x, rel_y, health]

    Stalker-Zealot enemy_feat:
        [available, distance, rel_x, rel_y, health, shield, type_0, type_1]

    Marine ally_feat:
        [visible, distance, rel_x, rel_y, health]

    Stalker-Zealot ally_feat:
        [visible, distance, rel_x, rel_y, health, shield, type_0, type_1]
    """
    L = obs_seg.shape[0]

    move_feats = obs_seg[:, :, 0:4]

    enemy_start = 4
    enemy_end = enemy_start + spec.n_enemies * spec.obs_enemy_dim
    enemy_raw = obs_seg[:, :, enemy_start:enemy_end].reshape(
        L, spec.n_agents, spec.n_enemies, spec.obs_enemy_dim
    )

    ally_start = enemy_end
    ally_end = ally_start + (spec.n_agents - 1) * spec.obs_ally_dim
    ally_raw = obs_seg[:, :, ally_start:ally_end].reshape(
        L, spec.n_agents, spec.n_agents - 1, spec.obs_ally_dim
    )

    own_raw = obs_seg[:, :, ally_end:ally_end + spec.obs_own_dim]

    enemy_available = enemy_raw[:, :, :, 0]
    enemy_distance = enemy_raw[:, :, :, 1]
    enemy_health = enemy_raw[:, :, :, 4]

    ally_visible = ally_raw[:, :, :, 0]
    ally_distance = ally_raw[:, :, :, 1]

    own_health = own_raw[:, :, 0]
    own_shield = None
    own_type = None

    if spec.task_type == "stalker_zealot":
        own_shield = own_raw[:, :, 1]
        own_type = own_raw[:, :, 2:4]

    return {
        "move_feats": move_feats,
        "enemy_available": enemy_available,
        "enemy_distance": enemy_distance,
        "enemy_health": enemy_health,
        "ally_visible": ally_visible,
        "ally_distance": ally_distance,
        "own_health": own_health,
        "own_shield": own_shield,
        "own_type": own_type,
    }


def hp_drop_norm(eff_hp: np.ndarray, valid_t: np.ndarray) -> float:
    idx = np.where(valid_t)[0]
    if len(idx) < 2:
        return 0.0

    hp_sum = eff_hp[idx].sum(axis=1)
    start_hp = max(float(hp_sum[0]), EPS)
    drops = np.maximum(0.0, hp_sum[:-1] - hp_sum[1:]).sum()

    return float(drops / start_hp)


def death_count(eff_hp: np.ndarray, valid_t: np.ndarray) -> int:
    idx = np.where(valid_t)[0]
    if len(idx) < 2:
        return 0

    count = 0
    for a, b in zip(idx[:-1], idx[1:]):
        count += int(np.logical_and(eff_hp[a] > EPS, eff_hp[b] <= EPS).sum())

    return count


def change_from_series(x: np.ndarray) -> float:
    y = x[~np.isnan(x)]
    if len(y) < 2:
        return 0.0
    return float(y[-1] - y[0])


def mean_from_series(x: np.ndarray) -> float:
    y = x[~np.isnan(x)]
    if len(y) == 0:
        return 0.0
    return float(y.mean())


def nearest_enemy_distance_series(
    ally_xy: np.ndarray,
    enemy_xy: np.ndarray,
    ally_alive: np.ndarray,
    enemy_alive: np.ndarray,
    valid_t: np.ndarray,
    group_mask: Optional[np.ndarray] = None,
) -> np.ndarray:
    L = ally_xy.shape[0]
    out = np.full(L, np.nan, dtype=np.float64)

    for t in range(L):
        if not valid_t[t]:
            continue

        a_mask = ally_alive[t].copy()
        if group_mask is not None:
            a_mask = np.logical_and(a_mask, group_mask[t])

        e_mask = enemy_alive[t]

        if a_mask.sum() == 0 or e_mask.sum() == 0:
            continue

        a_pos = ally_xy[t, a_mask]
        e_pos = enemy_xy[t, e_mask]

        d = np.linalg.norm(a_pos[:, None, :] - e_pos[None, :, :], axis=-1)
        out[t] = d.min(axis=1).mean()

    return out


def center_enemy_distance_series(
    ally_xy: np.ndarray,
    enemy_xy: np.ndarray,
    ally_alive: np.ndarray,
    enemy_alive: np.ndarray,
    valid_t: np.ndarray,
) -> np.ndarray:
    L = ally_xy.shape[0]
    out = np.full(L, np.nan, dtype=np.float64)

    for t in range(L):
        if not valid_t[t]:
            continue

        if ally_alive[t].sum() == 0 or enemy_alive[t].sum() == 0:
            continue

        ally_center = ally_xy[t, ally_alive[t]].mean(axis=0)
        enemy_center = enemy_xy[t, enemy_alive[t]].mean(axis=0)

        out[t] = np.linalg.norm(ally_center - enemy_center)

    return out


def team_spread_series(
    ally_xy: np.ndarray,
    ally_alive: np.ndarray,
    valid_t: np.ndarray,
) -> np.ndarray:
    L = ally_xy.shape[0]
    out = np.full(L, np.nan, dtype=np.float64)

    for t in range(L):
        if not valid_t[t]:
            continue

        mask = ally_alive[t]
        if mask.sum() < 2:
            out[t] = 0.0
            continue

        pos = ally_xy[t, mask]
        d = np.linalg.norm(pos[:, None, :] - pos[None, :, :], axis=-1)
        out[t] = d[np.triu_indices(pos.shape[0], k=1)].mean()

    return out


def action_ratios(actions: np.ndarray, valid_t: np.ndarray, alive_mask: np.ndarray) -> Dict[str, float]:
    valid_agent = np.logical_and(valid_t[:, None], alive_mask)
    denom = max(int(valid_agent.sum()), 1)

    return {
        "attack_ratio": float(np.logical_and(actions >= 6, valid_agent).sum() / denom),
        "move_ratio": float(np.logical_and(np.isin(actions, [2, 3, 4, 5]), valid_agent).sum() / denom),
        "stop_ratio": float(np.logical_and(actions == 1, valid_agent).sum() / denom),
    }


def same_target_ratio(
    actions: np.ndarray,
    valid_t: np.ndarray,
    alive_mask: np.ndarray,
    spec: MapSpec,
) -> float:
    ratios = []

    for t in range(actions.shape[0]):
        if not valid_t[t]:
            continue

        attack_mask = np.logical_and(actions[t] >= 6, alive_mask[t])
        attack_mask = np.logical_and(attack_mask, actions[t] < 6 + spec.n_enemies)

        if attack_mask.sum() == 0:
            continue

        targets = actions[t, attack_mask] - 6
        counts = np.bincount(targets, minlength=spec.n_enemies)

        ratios.append(counts.max() / max(len(targets), 1))

    return float(np.mean(ratios)) if ratios else 0.0


def target_switch_count(
    actions: np.ndarray,
    valid_t: np.ndarray,
    alive_mask: np.ndarray,
    spec: MapSpec,
) -> int:
    dominant_targets = []

    for t in range(actions.shape[0]):
        if not valid_t[t]:
            continue

        attack_mask = np.logical_and(actions[t] >= 6, alive_mask[t])
        attack_mask = np.logical_and(attack_mask, actions[t] < 6 + spec.n_enemies)

        if attack_mask.sum() == 0:
            continue

        targets = actions[t, attack_mask] - 6
        counts = np.bincount(targets, minlength=spec.n_enemies)

        dominant_targets.append(int(np.argmax(counts)))

    if len(dominant_targets) < 2:
        return 0

    return int(sum(cur != prev for prev, cur in zip(dominant_targets[:-1], dominant_targets[1:])))


def obs_local_stats(
    obs_parsed: Dict[str, np.ndarray],
    valid_t: np.ndarray,
    alive_mask: np.ndarray,
    spec: MapSpec,
    avail_actions_seg: Optional[np.ndarray] = None,
) -> Dict[str, float]:
    stats = {}

    valid_agent = np.logical_and(valid_t[:, None], alive_mask)
    denom_agent = max(int(valid_agent.sum()), 1)

    enemy_available = obs_parsed["enemy_available"]
    enemy_distance = obs_parsed["enemy_distance"]
    ally_visible = obs_parsed["ally_visible"]
    ally_distance = obs_parsed["ally_distance"]
    move_feats = obs_parsed["move_feats"]

    if avail_actions_seg is not None:
        attack_avail = avail_actions_seg[:, :, 6:6 + spec.n_enemies].astype(np.float32)
    else:
        attack_avail = enemy_available.astype(np.float32)

    agent_enemy_mask = valid_agent[:, :, None]

    stats["attack_available_ratio"] = float(
        (attack_avail * agent_enemy_mask).sum()
        / max(agent_enemy_mask.sum() * spec.n_enemies, 1)
    )

    any_enemy_available = (attack_avail > 0.5).any(axis=-1)
    stats["any_enemy_in_attack_range_ratio"] = float(
        np.logical_and(any_enemy_available, valid_agent).sum() / denom_agent
    )

    available_enemy_count = (attack_avail > 0.5).sum(axis=-1)
    stats["mean_available_enemy_count"] = float(
        (available_enemy_count * valid_agent).sum() / denom_agent
    )

    enemy_obs_mask = np.logical_and(
        agent_enemy_mask,
        np.logical_or(enemy_distance > EPS, enemy_available > 0.5),
    )

    if enemy_obs_mask.sum() > 0:
        stats["obs_mean_enemy_distance"] = float(enemy_distance[enemy_obs_mask].mean())
        stats["obs_min_enemy_distance"] = float(enemy_distance[enemy_obs_mask].min())
    else:
        stats["obs_mean_enemy_distance"] = 0.0
        stats["obs_min_enemy_distance"] = 0.0

    agent_ally_mask = valid_agent[:, :, None]
    visible_ally = ally_visible > 0.5

    stats["visible_ally_ratio"] = float(
        np.logical_and(visible_ally, agent_ally_mask).sum()
        / max(agent_ally_mask.sum() * max(ally_visible.shape[-1], 1), 1)
    )

    ally_dist_mask = np.logical_and(agent_ally_mask, visible_ally)
    if ally_dist_mask.sum() > 0:
        stats["obs_mean_ally_distance"] = float(ally_distance[ally_dist_mask].mean())
    else:
        stats["obs_mean_ally_distance"] = 0.0

    move_avail = move_feats > 0.5
    stats["move_available_ratio"] = float(
        np.logical_and(move_avail, valid_agent[:, :, None]).sum()
        / max(valid_agent.sum() * 4, 1)
    )

    return stats


def type_attack_ratio(
    actions: np.ndarray,
    valid_t: np.ndarray,
    alive_mask: np.ndarray,
    type_mask: np.ndarray,
) -> float:
    valid_agent = (valid_t[:, None] & alive_mask & type_mask)
    denom = int(valid_agent.sum())

    if denom == 0:
        return 0.0

    return float(np.logical_and(actions >= 6, valid_agent).sum() / denom)


def group_hp_drop_norm(
    eff_hp: np.ndarray,
    valid_t: np.ndarray,
    group_mask: np.ndarray,
) -> float:
    idx = np.where(valid_t)[0]
    if len(idx) < 2:
        return 0.0

    hp = np.asarray([eff_hp[t, group_mask[t]].sum() for t in idx], dtype=np.float64)

    start_hp = max(float(hp[0]), EPS)
    drops = np.maximum(0.0, hp[:-1] - hp[1:]).sum()

    return float(drops / start_hp)


def stable_unit_type_mask(ally_type: np.ndarray, valid_t: np.ndarray, type_idx: int) -> np.ndarray:
    """Infer each agent's type once, then broadcast it over the whole segment."""
    L, n_agents, _ = ally_type.shape
    stable = np.full(n_agents, -1, dtype=np.int64)

    for agent_id in range(n_agents):
        candidates = ally_type[valid_t, agent_id]
        nonzero = candidates[candidates.sum(axis=-1) > 0.5]
        if len(nonzero) > 0:
            stable[agent_id] = int(np.argmax(nonzero[0]))

    return np.broadcast_to(stable[None, :] == type_idx, (L, n_agents))


def compute_segment_stats(
    state_seg: np.ndarray,
    obs_seg: np.ndarray,
    actions_seg: np.ndarray,
    filled_seg: np.ndarray,
    spec: MapSpec,
    avail_actions_seg: Optional[np.ndarray] = None,
) -> Dict[str, float]:
    if actions_seg.ndim == 3:
        actions_seg = actions_seg[:, :, 0]
    actions_seg = actions_seg.astype(np.int64)

    if filled_seg.ndim == 2:
        filled_seg = filled_seg[:, 0]

    valid_t = filled_seg > 0.5

    state_info = parse_state(state_seg, spec)
    obs_info = parse_obs(obs_seg, spec)

    ally_eff_hp = state_info["ally_eff_hp"]
    enemy_eff_hp = state_info["enemy_eff_hp"]
    ally_xy = state_info["ally_xy"]
    enemy_xy = state_info["enemy_xy"]

    ally_alive = ally_eff_hp > EPS
    enemy_alive = enemy_eff_hp > EPS

    stats = {}

    # action-based
    stats.update(action_ratios(actions_seg, valid_t, ally_alive))
    stats["same_target_ratio"] = same_target_ratio(actions_seg, valid_t, ally_alive, spec)
    stats["target_switch_count"] = target_switch_count(actions_seg, valid_t, ally_alive, spec)

    # obs-based local-view
    stats.update(
        obs_local_stats(
            obs_parsed=obs_info,
            valid_t=valid_t,
            alive_mask=ally_alive,
            spec=spec,
            avail_actions_seg=avail_actions_seg,
        )
    )

    # state-based HP and death
    stats["enemy_hp_drop_norm"] = hp_drop_norm(enemy_eff_hp, valid_t)
    stats["ally_hp_drop_norm"] = hp_drop_norm(ally_eff_hp, valid_t)
    stats["enemy_death_count"] = death_count(enemy_eff_hp, valid_t)
    stats["ally_death_count"] = death_count(ally_eff_hp, valid_t)

    # state-based geometry
    mean_enemy_dist = nearest_enemy_distance_series(
        ally_xy, enemy_xy, ally_alive, enemy_alive, valid_t
    )
    stats["mean_enemy_distance_change"] = change_from_series(mean_enemy_dist)

    center_enemy_dist = center_enemy_distance_series(
        ally_xy, enemy_xy, ally_alive, enemy_alive, valid_t
    )
    stats["team_center_enemy_distance_change"] = change_from_series(center_enemy_dist)

    spread = team_spread_series(ally_xy, ally_alive, valid_t)
    stats["team_spread_change"] = change_from_series(spread)

    # Stalker-Zealot extra stats
    if spec.task_type == "stalker_zealot":
        ally_type = state_info["ally_type"]
        zealot_mask = stable_unit_type_mask(ally_type, valid_t, ZEALOT_TYPE_IDX)
        stalker_mask = stable_unit_type_mask(ally_type, valid_t, STALKER_TYPE_IDX)

        zealot_dist = nearest_enemy_distance_series(
            ally_xy, enemy_xy, ally_alive, enemy_alive, valid_t, group_mask=zealot_mask
        )
        stalker_dist = nearest_enemy_distance_series(
            ally_xy, enemy_xy, ally_alive, enemy_alive, valid_t, group_mask=stalker_mask
        )

        stats["zealot_mean_enemy_distance"] = mean_from_series(zealot_dist)
        stats["stalker_mean_enemy_distance"] = mean_from_series(stalker_dist)

        stats["zealot_enemy_distance_change"] = change_from_series(zealot_dist)
        stats["stalker_enemy_distance_change"] = change_from_series(stalker_dist)

        stats["zealot_hp_shield_drop_norm"] = group_hp_drop_norm(
            ally_eff_hp, valid_t, zealot_mask
        )
        stats["stalker_hp_shield_drop_norm"] = group_hp_drop_norm(
            ally_eff_hp, valid_t, stalker_mask
        )

        stats["zealot_attack_ratio"] = type_attack_ratio(
            actions_seg, valid_t, ally_alive, zealot_mask
        )
        stats["stalker_attack_ratio"] = type_attack_ratio(
            actions_seg, valid_t, ally_alive, stalker_mask
        )

        valid_gap = np.logical_and(~np.isnan(zealot_dist), ~np.isnan(stalker_dist))
        if valid_gap.sum() > 0:
            # >0 表示 Zealot 比 Stalker 更靠近敌人
            stats["frontline_gap"] = float((stalker_dist[valid_gap] - zealot_dist[valid_gap]).mean())
        else:
            stats["frontline_gap"] = 0.0

    return stats


def iter_h5_files(root: Path):
    if root.is_file() and root.suffix in {".h5", ".hdf5"}:
        yield root
        return

    for suffix in ("*.h5", "*.hdf5"):
        yield from root.rglob(suffix)


def validate_shapes(h5_path: Path, spec: MapSpec, states, obs, actions, avail_actions):
    errors = []

    if states.shape[-1] != spec.state_dim:
        errors.append(f"state_dim got {states.shape[-1]}, expected {spec.state_dim}")
    if obs.shape[2] != spec.n_agents or obs.shape[3] != spec.obs_dim:
        errors.append(f"obs tail got {obs.shape[2:]}, expected ({spec.n_agents}, {spec.obs_dim})")
    if actions.shape[2] != spec.n_agents:
        errors.append(f"actions n_agents got {actions.shape[2]}, expected {spec.n_agents}")
    if avail_actions is not None and (
        avail_actions.shape[2] != spec.n_agents or avail_actions.shape[3] != spec.n_actions
    ):
        errors.append(
            f"avail_actions tail got {avail_actions.shape[2:]}, "
            f"expected ({spec.n_agents}, {spec.n_actions})"
        )

    if errors:
        raise ValueError(f"{h5_path} does not match inferred spec {spec.name}: " + "; ".join(errors))


def resolve_episode_indices(
    num_eps: int,
    max_episodes: Optional[int],
    sample_episodes: bool,
    seed: int,
) -> Iterable[int]:
    if max_episodes is None or max_episodes >= num_eps:
        return range(num_eps)

    if sample_episodes:
        rng = random.Random(seed)
        return sorted(rng.sample(range(num_eps), max_episodes))

    return range(max_episodes)


def process_file(
    h5_path: Path,
    output_f,
    segment_len: int,
    keep_tail: bool,
    min_valid_steps: int,
    max_episodes: Optional[int] = None,
    sample_episodes: bool = False,
    seed: int = 0,
):
    spec = infer_map_spec(h5_path)
    quality = get_quality_name(h5_path)

    with h5py.File(h5_path, "r") as f:
        for key in ["state", "obs", "actions"]:
            if key not in f:
                raise KeyError(f"{h5_path} must contain key: {key}")

        states = f["state"]
        obs = f["obs"]
        actions = f["actions"]
        filled = f["filled"] if "filled" in f else None
        avail_actions = f["avail_actions"] if "avail_actions" in f else None

        validate_shapes(h5_path, spec, states, obs, actions, avail_actions)

        num_eps, T = states.shape[0], states.shape[1]

        for ep in resolve_episode_indices(num_eps, max_episodes, sample_episodes, seed):
            ep_filled = np.ones((T, 1), dtype=np.float32) if filled is None else filled[ep]

            valid_steps = np.where(ep_filled[:, 0] > 0.5)[0]
            if len(valid_steps) == 0:
                continue

            last_valid = int(valid_steps[-1]) + 1

            starts = list(range(0, last_valid, segment_len))

            for start in starts:
                end = min(start + segment_len, last_valid)

                if end - start < segment_len and not keep_tail:
                    continue

                if end - start < min_valid_steps:
                    continue

                filled_seg = ep_filled[start:end]
                if int((filled_seg[:, 0] > 0.5).sum()) < min_valid_steps:
                    continue

                avail_seg = None
                if avail_actions is not None:
                    avail_seg = avail_actions[ep, start:end]

                stats = compute_segment_stats(
                    state_seg=states[ep, start:end],
                    obs_seg=obs[ep, start:end],
                    actions_seg=actions[ep, start:end],
                    filled_seg=filled_seg,
                    spec=spec,
                    avail_actions_seg=avail_seg,
                )

                record = {
                    "map": spec.name,
                    "task_type": spec.task_type,
                    "quality": quality,
                    "file": str(h5_path),
                    "episode": ep,
                    "start": start,
                    "end": end,
                    "segment_len": end - start,
                    "stats": stats,
                }

                output_f.write(json.dumps(record, ensure_ascii=False) + "\n")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=str, required=True, help="Dataset root directory.")
    parser.add_argument("--output", type=str, required=True, help="Output JSONL file.")
    parser.add_argument("--segment-len", type=int, default=5, help="Fixed segment length. Default: 5.")
    parser.add_argument("--keep-tail", action="store_true", help="Keep the last segment if shorter than segment_len.")
    parser.add_argument("--min-valid-steps", type=int, default=2, help="Minimum valid timesteps for a segment.")
    parser.add_argument("--max-episodes", type=int, default=None, help="Process at most this many episodes per file.")
    parser.add_argument("--sample-episodes", action="store_true", help="Randomly sample episodes instead of taking the first N.")
    parser.add_argument("--seed", type=int, default=0, help="Random seed used with --sample-episodes.")
    args = parser.parse_args()

    root = Path(args.root)
    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    h5_files = list(iter_h5_files(root))
    if len(h5_files) == 0:
        raise FileNotFoundError(f"No .h5 or .hdf5 files found under {root}")

    with output_path.open("w", encoding="utf-8") as output_f:
        for h5_path in h5_files:
            print(f"Processing {h5_path}")
            process_file(
                h5_path=h5_path,
                output_f=output_f,
                segment_len=args.segment_len,
                keep_tail=args.keep_tail,
                min_valid_steps=args.min_valid_steps,
                max_episodes=args.max_episodes,
                sample_episodes=args.sample_episodes,
                seed=args.seed,
            )

    print(f"Done. Saved to: {output_path}")


if __name__ == "__main__":
    main()
