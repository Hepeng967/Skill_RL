#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""Prompt templates for iterating SMAC skill label functions."""

from __future__ import annotations

import json
from textwrap import dedent


TASK_DESCRIPTIONS = {
    "marine": (
        "Marine micromanagement in SMAC. Agents are identical ranged units. "
        "Useful signals include movement/attack ratios, focus-fire consistency, "
        "target switches, HP drops, team spread, and distance to enemies."
    ),
    "stalker_zealot": (
        "Protoss Stalker-Zealot micromanagement in SMAC. Zealots are melee frontliners; "
        "Stalkers are ranged backline units. Useful signals include frontline gap, "
        "unit-type attack ratios, HP/shield drops, focus-fire consistency, and kiting distance."
    ),
}


LABEL_DESCRIPTIONS = {
    "INITIAL_FORMING_ADVANCE": "Marines form up and move toward enemies before sustained combat; movement is high and enemy damage is low.",
    "FOCUS_FIRE": "Most attacking agents repeatedly target the same enemy, producing clear enemy HP loss or kills.",
    "HIT_AND_RUN": "Agents alternate attacking and moving while maintaining or increasing distance, often with moderate enemy pressure.",
    "DISPERSE_LINEUP": "Team spread increases to form a wider line or reduce clumping while keeping engagement possible.",
    "GROUPING_REGROUP": "Agents reduce spread or stay close to regroup, often with less attacking than pure focus-fire.",
    "TARGET_SWITCH_OVERKILL_AVOIDANCE": "Dominant attack target changes after damage/kills, indicating retargeting to avoid wasted fire.",
    "FULL_RETREAT_REPOSITION": "Movement dominates while attack availability or attack ratio is low and distance to enemies increases.",
    "FORMATION_ADVANCE": "Stalker-Zealot team advances toward enemies in formation before decisive engagement.",
    "GROUPING_COORDINATION": "Mixed units stay coordinated or regroup; spread is stable/decreasing and allies remain visible.",
    "FRONTLINE_BACKLINE_ENGAGE": "Zealots front the engagement while Stalkers contribute ranged fire from behind.",
    "HIT_AND_RUN_KITING": "Ranged units poke or kite, with movement mixed into attacks and distance maintained or increased.",
    "FRONTLINE_ABSORB_BACKLINE_FIRE": "Zealots absorb frontline damage while Stalkers attack from safer distance.",
    "CLOSE_RANGE_ENGAGEMENT": "Many enemies are in range, attack ratio is high, and distances are short.",
    "LONG_RANGE_POKE_KITING": "Stalkers attack more than Zealots while keeping longer distance or pulling back.",
    "RETREAT_REPOSITION": "Team backs off or repositions, with movement high and enemy distance increasing.",
}


LABEL_FUNCTION_CONTRACT = dedent(
    """
    Label function contract:
    - Input: one segment dictionary with keys:
      - map, task_type, quality, episode, start, end, segment_len
      - stats: numeric segment statistics from segment_stats_calculate.py
    - Each function must return a dict:
      {"label": str, "match": bool, "score": float in [0, 1], "reason": str}
    - Keep functions deterministic, fast, and based only on segment["stats"] plus metadata.
    - The dispatcher function evaluate_segment(segment, skill_set) must return a list of matched dicts.
    """
).strip()


STRUCTURED_LF_TEMPLATE = dedent(
    """
    Required structured LF style:
    - Keep a top-level LF_METADATA dict with skill_set, revision_intent, and evidence_schema.
    - Keep a top-level LF_CHANGELOG list. Every LLM revision must append one dict:
      {"issue_type": "conflict"|"abstain", "target_skills": [...], "change": "...", "expected_effect": "..."}.
    - Keep each LF organized as:
      1. read stats
      2. compute named evidence booleans or strengths
      3. combine evidence into match
      4. return result(label, match, score, reason)
    - Do not hide important thresholds inside unexplained arithmetic. Name them in local variables.

    Minimal example:
    ```python
    LF_METADATA = {
        "skill_set": "example_skills",
        "revision_intent": "coverage_conflict_balance",
        "evidence_schema": {
            "SKILL_A": {
                "positive": ["feature_x high", "feature_y low"],
                "negative": ["feature_z very high"],
            }
        },
    }

    LF_CHANGELOG = [
        {
            "issue_type": "initial",
            "target_skills": ["SKILL_A"],
            "change": "created structured initial rules",
            "expected_effect": "provide interpretable single-label coverage",
        }
    ]

    def lf_SKILL_A(segment: dict) -> dict:
        x = stat(segment, "feature_x")
        y = stat(segment, "feature_y")
        z = stat(segment, "feature_z")

        x_high = x >= 0.50
        y_low = y <= 0.30
        z_too_high = z >= 0.80

        match = x_high and y_low and not z_too_high
        score = clamp_score(x, 1.0 - y, 1.0 - z)
        return result("SKILL_A", match, score, "feature_x high, feature_y low, feature_z not dominant")
    ```
    """
).strip()


def build_initial_label_function_prompt(
    *,
    task_type: str,
    skill_set: str,
    skill_labels: list[str],
    stats_schema: list[str],
    seed_source: str,
) -> list[dict]:
    """Build chat messages asking the LLM to create the initial label functions."""
    label_notes = {label: LABEL_DESCRIPTIONS.get(label, "") for label in skill_labels}

    system = (
        "You write deterministic Python rule-based label functions for offline SMAC trajectory segments. "
        "Return only a complete Python file in one ```python code block```."
    )
    user = f"""
Task type: {task_type}
Task summary: {TASK_DESCRIPTIONS.get(task_type, task_type)}
Skill set: {skill_set}
Skill labels: {skill_labels}
Label meanings: {json.dumps(label_notes, ensure_ascii=False)}
Available stats: {stats_schema}

Requirements:
- Preserve this contract exactly: {LABEL_FUNCTION_CONTRACT}
- Define SKILL_SETS, LABEL_FUNCTIONS, evaluate_segment(segment, skill_set), and score_segment(segment, skill_set).
- Use only deterministic numeric rules over segment["stats"] and metadata.
- Balance coverage and exclusivity: high abstain rate is also a failure, not a success.
- Do not reduce conflicts by making every predicate overly narrow.
- Follow this structured LF style: {STRUCTURED_LF_TEMPLATE}
- Avoid importing project files or network libraries.
- Keep the file self-contained.

You may use this seed implementation as a style reference, but rewrite thresholds/logic if useful:
```python
{seed_source}
```
"""

    return [
        {"role": "system", "content": system},
        {"role": "user", "content": dedent(user).strip()},
    ]


def build_revision_prompt(
    *,
    task_type: str,
    skill_set: str,
    issue_type: str,
    issue_labels: list[str],
    issue_segments: list[dict],
    current_source: str,
    recent_metrics: dict | None = None,
    current_outcomes: list[dict] | None = None,
) -> list[dict]:
    """Build concise chat messages asking the LLM to revise LF failure cases."""
    compact_segments = []
    for segment in issue_segments:
        stats = segment.get("stats", {})
        compact_segments.append(
            {
                "map": segment.get("map"),
                "task_type": segment.get("task_type"),
                "episode": segment.get("episode"),
                "start": segment.get("start"),
                "end": segment.get("end"),
                "segment_len": segment.get("segment_len"),
                "stats": {k: round(float(v), 6) for k, v in stats.items()},
            }
        )
    label_notes = {label: LABEL_DESCRIPTIONS.get(label, "") for label in issue_labels}

    system = (
        "You revise Python rule-based label functions for offline SMAC trajectory segments. "
        "Make the smallest structured code change that improves the shown failure cases while preserving the LF contract. "
        "Return only a complete Python file in one ```python code block```."
    )

    user = f"""
Task type: {task_type}
Task summary: {TASK_DESCRIPTIONS.get(task_type, task_type)}
Skill set: {skill_set}
Issue type: {issue_type}
Issue labels: {issue_labels}
Label meanings: {json.dumps(label_notes, ensure_ascii=False)}

Goal:
- Preserve the public contract: {LABEL_FUNCTION_CONTRACT}
- Follow the structured LF style: {STRUCTURED_LF_TEMPLATE}
- Append exactly one LF_CHANGELOG entry describing this revision.
- If issue_type is "conflict", make the issue segment match exactly one semantically appropriate skill.
- If issue_type is "abstain", cover recurring abstain patterns without collapsing different skills into one label.
- A high abstain rate is a failure. Do not solve conflict by simply narrowing all predicates.
- Prefer a small number of targeted changes to the relevant LF(s).

Recent metrics:
{json.dumps(recent_metrics or {{}}, ensure_ascii=False, indent=2)}

Current outcomes for issue segments:
{json.dumps(current_outcomes or [], ensure_ascii=False, indent=2)}

Issue segments:
{json.dumps(compact_segments, ensure_ascii=False, indent=2)}

Current Python source:
```python
{current_source}
```
"""

    return [
        {"role": "system", "content": system},
        {"role": "user", "content": dedent(user).strip()},
    ]
