#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""Initial rule-based SMAC skill label functions.

Each label function accepts one segment record:
{
    "map": str,
    "task_type": "marine" | "stalker_zealot",
    "stats": {"attack_ratio": float, ...}
}

It returns:
{"label": str, "match": bool, "score": float, "reason": str}
"""

from __future__ import annotations

from typing import Callable


MARINE_SKILLS_5 = [
    "INITIAL_FORMING_ADVANCE",
    "FOCUS_FIRE",
    "HIT_AND_RUN",
    "DISPERSE_LINEUP",
    "GROUPING_REGROUP",
]

MARINE_SKILLS_7 = [
    "INITIAL_FORMING_ADVANCE",
    "GROUPING_REGROUP",
    "FOCUS_FIRE",
    "TARGET_SWITCH_OVERKILL_AVOIDANCE",
    "HIT_AND_RUN",
    "FULL_RETREAT_REPOSITION",
    "DISPERSE_LINEUP",
]

STALKER_ZEALOT_SKILLS_5 = [
    "FORMATION_ADVANCE",
    "GROUPING_COORDINATION",
    "FOCUS_FIRE",
    "FRONTLINE_BACKLINE_ENGAGE",
    "HIT_AND_RUN_KITING",
]

STALKER_ZEALOT_SKILLS_7 = [
    "FORMATION_ADVANCE",
    "GROUPING_COORDINATION",
    "FOCUS_FIRE",
    "FRONTLINE_ABSORB_BACKLINE_FIRE",
    "CLOSE_RANGE_ENGAGEMENT",
    "LONG_RANGE_POKE_KITING",
    "RETREAT_REPOSITION",
]

SKILL_SETS = {
    "marine_skills_5": MARINE_SKILLS_5,
    "marine_skills_7": MARINE_SKILLS_7,
    "stalker_zealot_skills_5": STALKER_ZEALOT_SKILLS_5,
    "stalker_zealot_skills_7": STALKER_ZEALOT_SKILLS_7,
}


def stat(segment: dict, name: str, default: float = 0.0) -> float:
    return float(segment.get("stats", {}).get(name, default))


def result(label: str, match: bool, score: float, reason: str) -> dict:
    score = max(0.0, min(1.0, float(score)))
    return {"label": label, "match": bool(match), "score": score, "reason": reason}


def clamp_score(*values: float) -> float:
    if not values:
        return 0.0
    return max(0.0, min(1.0, sum(values) / len(values)))


def lf_INITIAL_FORMING_ADVANCE(segment: dict) -> dict:
    move = stat(segment, "move_ratio")
    attack = stat(segment, "attack_ratio")
    dist_change = stat(segment, "team_center_enemy_distance_change")
    enemy_drop = stat(segment, "enemy_hp_drop_norm")
    score = clamp_score(move, max(0.0, -dist_change), 1.0 - attack, 1.0 - enemy_drop)
    match = move >= 0.45 and attack <= 0.45 and dist_change < -0.02 and enemy_drop <= 0.25
    return result("INITIAL_FORMING_ADVANCE", match, score, "move toward enemies before sustained damage")


def lf_FOCUS_FIRE(segment: dict) -> dict:
    attack = stat(segment, "attack_ratio")
    same = stat(segment, "same_target_ratio")
    enemy_drop = stat(segment, "enemy_hp_drop_norm")
    score = clamp_score(attack, same, min(1.0, enemy_drop * 1.5))
    match = attack >= 0.55 and same >= 0.75 and enemy_drop >= 0.20
    return result("FOCUS_FIRE", match, score, "high attack ratio with shared target and enemy HP drop")


def lf_HIT_AND_RUN(segment: dict) -> dict:
    attack = stat(segment, "attack_ratio")
    move = stat(segment, "move_ratio")
    dist_change = stat(segment, "team_center_enemy_distance_change")
    enemy_drop = stat(segment, "enemy_hp_drop_norm")
    score = clamp_score(attack, move, max(0.0, dist_change + 0.25), enemy_drop)
    match = attack >= 0.30 and move >= 0.25 and dist_change >= -0.04 and enemy_drop > 0.05
    return result("HIT_AND_RUN", match, score, "mixed attacking and moving while not simply closing distance")


def lf_DISPERSE_LINEUP(segment: dict) -> dict:
    spread_change = stat(segment, "team_spread_change")
    visible = stat(segment, "visible_ally_ratio")
    move = stat(segment, "move_ratio")
    score = clamp_score(min(1.0, max(0.0, spread_change) * 8.0), visible, move)
    match = spread_change >= 0.025 and visible >= 0.65
    return result("DISPERSE_LINEUP", match, score, "team spread increases into a wider line")


def lf_GROUPING_REGROUP(segment: dict) -> dict:
    spread_change = stat(segment, "team_spread_change")
    visible = stat(segment, "visible_ally_ratio")
    attack = stat(segment, "attack_ratio")
    score = clamp_score(min(1.0, max(0.0, -spread_change) * 8.0), visible, 1.0 - max(0.0, attack - 0.65))
    match = spread_change <= -0.020 and visible >= 0.65
    return result("GROUPING_REGROUP", match, score, "team spread decreases or units regroup")


def lf_TARGET_SWITCH_OVERKILL_AVOIDANCE(segment: dict) -> dict:
    switches = stat(segment, "target_switch_count")
    attack = stat(segment, "attack_ratio")
    enemy_drop = stat(segment, "enemy_hp_drop_norm")
    score = clamp_score(min(1.0, switches / 3.0), attack, enemy_drop)
    match = switches >= 2 and attack >= 0.45 and enemy_drop >= 0.20
    return result("TARGET_SWITCH_OVERKILL_AVOIDANCE", match, score, "dominant target changes during active firing")


def lf_FULL_RETREAT_REPOSITION(segment: dict) -> dict:
    move = stat(segment, "move_ratio")
    attack = stat(segment, "attack_ratio")
    dist_change = stat(segment, "team_center_enemy_distance_change")
    available = stat(segment, "any_enemy_in_attack_range_ratio")
    score = clamp_score(move, 1.0 - attack, max(0.0, dist_change + 0.25), 1.0 - available)
    match = move >= 0.45 and attack <= 0.35 and dist_change > 0.02
    return result("FULL_RETREAT_REPOSITION", match, score, "movement away or repositioning with low attack")


def lf_FORMATION_ADVANCE(segment: dict) -> dict:
    move = stat(segment, "move_ratio")
    attack = stat(segment, "attack_ratio")
    dist_change = stat(segment, "team_center_enemy_distance_change")
    spread_change = stat(segment, "team_spread_change")
    score = clamp_score(move, max(0.0, -dist_change), 1.0 - abs(spread_change) * 8.0, 1.0 - attack)
    match = move >= 0.35 and attack <= 0.50 and dist_change < -0.02 and abs(spread_change) <= 0.05
    return result("FORMATION_ADVANCE", match, score, "mixed army advances in formation")


def lf_GROUPING_COORDINATION(segment: dict) -> dict:
    visible = stat(segment, "visible_ally_ratio")
    spread_change = stat(segment, "team_spread_change")
    gap = abs(stat(segment, "frontline_gap"))
    score = clamp_score(visible, 1.0 - min(1.0, abs(spread_change) * 8.0), 1.0 - min(1.0, gap))
    match = visible >= 0.70 and spread_change <= 0.015
    return result("GROUPING_COORDINATION", match, score, "allies stay visible and coordinated")


def lf_FRONTLINE_BACKLINE_ENGAGE(segment: dict) -> dict:
    gap = stat(segment, "frontline_gap")
    zealot_attack = stat(segment, "zealot_attack_ratio")
    stalker_attack = stat(segment, "stalker_attack_ratio")
    enemy_drop = stat(segment, "enemy_hp_drop_norm")
    score = clamp_score(max(0.0, gap), zealot_attack, stalker_attack, enemy_drop)
    match = gap > 0.03 and zealot_attack >= 0.30 and stalker_attack >= 0.30
    return result("FRONTLINE_BACKLINE_ENGAGE", match, score, "zealots closer while stalkers also fire")


def lf_HIT_AND_RUN_KITING(segment: dict) -> dict:
    move = stat(segment, "move_ratio")
    attack = stat(segment, "attack_ratio")
    stalker_attack = stat(segment, "stalker_attack_ratio")
    stalker_dist_change = stat(segment, "stalker_enemy_distance_change")
    score = clamp_score(move, attack, stalker_attack, max(0.0, stalker_dist_change + 0.25))
    match = move >= 0.25 and attack >= 0.30 and stalker_attack >= 0.35 and stalker_dist_change >= -0.02
    return result("HIT_AND_RUN_KITING", match, score, "stalkers attack while maintaining or increasing range")


def lf_FRONTLINE_ABSORB_BACKLINE_FIRE(segment: dict) -> dict:
    gap = stat(segment, "frontline_gap")
    zealot_drop = stat(segment, "zealot_hp_shield_drop_norm")
    stalker_attack = stat(segment, "stalker_attack_ratio")
    score = clamp_score(max(0.0, gap), zealot_drop, stalker_attack)
    match = gap > 0.03 and zealot_drop >= 0.10 and stalker_attack >= 0.35
    return result("FRONTLINE_ABSORB_BACKLINE_FIRE", match, score, "zealots take damage while stalkers fire")


def lf_CLOSE_RANGE_ENGAGEMENT(segment: dict) -> dict:
    attack = stat(segment, "attack_ratio")
    in_range = stat(segment, "any_enemy_in_attack_range_ratio")
    min_dist = stat(segment, "obs_min_enemy_distance")
    score = clamp_score(attack, in_range, 1.0 - min_dist)
    match = attack >= 0.60 and in_range >= 0.70 and min_dist <= 0.55
    return result("CLOSE_RANGE_ENGAGEMENT", match, score, "close fight with many enemies in range")


def lf_LONG_RANGE_POKE_KITING(segment: dict) -> dict:
    stalker_attack = stat(segment, "stalker_attack_ratio")
    zealot_attack = stat(segment, "zealot_attack_ratio")
    stalker_dist = stat(segment, "stalker_mean_enemy_distance")
    dist_change = stat(segment, "stalker_enemy_distance_change")
    score = clamp_score(stalker_attack, max(0.0, stalker_attack - zealot_attack + 0.5), stalker_dist, max(0.0, dist_change + 0.25))
    match = stalker_attack >= 0.35 and stalker_attack > zealot_attack + 0.15 and stalker_dist >= 0.45
    return result("LONG_RANGE_POKE_KITING", match, score, "stalkers poke more than zealots from longer range")


def lf_RETREAT_REPOSITION(segment: dict) -> dict:
    move = stat(segment, "move_ratio")
    attack = stat(segment, "attack_ratio")
    dist_change = stat(segment, "team_center_enemy_distance_change")
    score = clamp_score(move, 1.0 - attack, max(0.0, dist_change + 0.25))
    match = move >= 0.40 and attack <= 0.40 and dist_change > 0.02
    return result("RETREAT_REPOSITION", match, score, "mixed army retreats or repositions")


LABEL_FUNCTIONS: dict[str, Callable[[dict], dict]] = {
    "INITIAL_FORMING_ADVANCE": lf_INITIAL_FORMING_ADVANCE,
    "FOCUS_FIRE": lf_FOCUS_FIRE,
    "HIT_AND_RUN": lf_HIT_AND_RUN,
    "DISPERSE_LINEUP": lf_DISPERSE_LINEUP,
    "GROUPING_REGROUP": lf_GROUPING_REGROUP,
    "TARGET_SWITCH_OVERKILL_AVOIDANCE": lf_TARGET_SWITCH_OVERKILL_AVOIDANCE,
    "FULL_RETREAT_REPOSITION": lf_FULL_RETREAT_REPOSITION,
    "FORMATION_ADVANCE": lf_FORMATION_ADVANCE,
    "GROUPING_COORDINATION": lf_GROUPING_COORDINATION,
    "FRONTLINE_BACKLINE_ENGAGE": lf_FRONTLINE_BACKLINE_ENGAGE,
    "HIT_AND_RUN_KITING": lf_HIT_AND_RUN_KITING,
    "FRONTLINE_ABSORB_BACKLINE_FIRE": lf_FRONTLINE_ABSORB_BACKLINE_FIRE,
    "CLOSE_RANGE_ENGAGEMENT": lf_CLOSE_RANGE_ENGAGEMENT,
    "LONG_RANGE_POKE_KITING": lf_LONG_RANGE_POKE_KITING,
    "RETREAT_REPOSITION": lf_RETREAT_REPOSITION,
}


def evaluate_segment(segment: dict, skill_set: str) -> list[dict]:
    labels = SKILL_SETS[skill_set]
    matches = []
    for label in labels:
        decision = LABEL_FUNCTIONS[label](segment)
        if decision["match"]:
            matches.append(decision)
    return matches


def score_segment(segment: dict, skill_set: str) -> list[dict]:
    labels = SKILL_SETS[skill_set]
    return sorted(
        [LABEL_FUNCTIONS[label](segment) for label in labels],
        key=lambda item: item["score"],
        reverse=True,
    )
