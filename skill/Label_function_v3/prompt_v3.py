#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""V3 prompt helpers for low-frequency skill-set review."""

from __future__ import annotations

import json
from textwrap import dedent

from call_LLM.prompt import (
    LABEL_DESCRIPTIONS,
    LABEL_FUNCTION_CONTRACT,
    STRUCTURED_LF_TEMPLATE,
    TASK_DESCRIPTIONS,
    build_initial_label_function_prompt,
    build_revision_prompt,
)


def compact_segment(segment: dict) -> dict:
    stats = segment.get("stats", {})
    return {
        "map": segment.get("map"),
        "task_type": segment.get("task_type"),
        "quality": segment.get("quality"),
        "episode": segment.get("episode"),
        "start": segment.get("start"),
        "end": segment.get("end"),
        "segment_len": segment.get("segment_len"),
        "stats": {k: round(float(v), 6) for k, v in stats.items()},
    }


def build_skill_add_prompt(
    *,
    task_type: str,
    skill_set: str,
    active_skill_labels: list[str],
    abstain_segments: list[dict],
    current_source: str,
    recent_metrics: dict | None = None,
    current_outcomes: list[dict] | None = None,
    max_new_skills: int = 1,
) -> list[dict]:
    """Ask the LLM whether abstain evidence supports adding a new skill."""
    compact_segments = [compact_segment(segment) for segment in abstain_segments]
    label_notes = {label: LABEL_DESCRIPTIONS.get(label, "") for label in active_skill_labels}

    system = (
        "You review a deterministic Python stats-based SMAC label-function file. "
        "Decide whether recurring abstain cases reveal a missing, coherent, behaviorally distinct skill. "
        "Return only a complete Python file in one ```python code block```."
    )

    user = f"""
Task type: {task_type}
Task summary: {TASK_DESCRIPTIONS.get(task_type, task_type)}
Skill set key: {skill_set}
Current active skill labels: {active_skill_labels}
Current label meanings: {json.dumps(label_notes, ensure_ascii=False)}

Goal:
- Preserve the public contract: {LABEL_FUNCTION_CONTRACT}
- Preserve deterministic stats-based execution. Do not introduce natural-language or LLM calls into the LF file.
- Follow the structured LF style: {STRUCTURED_LF_TEMPLATE}
- You may add at most {max_new_skills} new skill label(s).
- Add a new skill only if the abstain cases show a repeated, coherent, behaviorally distinct pattern.
- Do not add a new skill merely to reduce abstain.
- If abstain cases look noisy, low-quality, or not semantically reusable, keep the skill set unchanged and only make a minimal LF refinement if clearly justified.
- If adding a skill:
  1. add a clear UPPER_SNAKE_CASE label to SKILL_SETS["{skill_set}"],
  2. define exactly one corresponding lf_<LABEL>(segment) function per new label,
  3. register it in LABEL_FUNCTIONS,
  4. append one LF_CHANGELOG entry explaining the new skill and evidence,
  5. make its predicate narrow enough to avoid stealing existing skills.
- Do not remove, rename, or reorder existing labels unless absolutely necessary.
- Keep the file self-contained and import-free except standard library typing if already present.

Recent metrics:
{json.dumps(recent_metrics or {{}}, ensure_ascii=False, indent=2)}

Current outcomes for these abstain examples:
{json.dumps(current_outcomes or [], ensure_ascii=False, indent=2)}

Representative abstain segments:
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


__all__ = [
    "build_initial_label_function_prompt",
    "build_revision_prompt",
    "build_skill_add_prompt",
]
