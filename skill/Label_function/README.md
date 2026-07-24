# Label Function Iteration

Files:

- `label_functions_initial.py`: local seed/reference implementation.
- `label_functions_temp.py`: mutable working copy created by `iterate_label_functions.py`.
- `label_functions_checkpoint_XX.py`: process checkpoints, at most 10 by default.
- `iteration_metrics.jsonl`: coverage/single/conflict/abstain rates over the iteration.
- `conflict_cases.jsonl`: conflict segments and labels before/after optional LLM revision.
- `abstain_cases.jsonl`: abstain segments sampled for optional coverage-oriented LLM revision.

Current iteration loop:

1. Run the active LF set on each segment.
2. If a segment has multiple matched labels, ask the LLM for a structured conflict revision.
3. Every `--abstain-revision-every` abstain cases, ask the LLM for a structured coverage revision using recent abstain examples.
4. Accept a candidate revision only when the current failure case improves and the recent-window objective does not get worse.

The lightweight acceptance objective rewards single-label assignments and penalizes both conflicts and abstains:

```text
score = single_label_rate - conflict_rate - 0.7 * abstain_rate
```

LLM-generated LF code is prompted to keep a structured form:

```python
LF_METADATA = {
    "skill_set": "marine_skills_5",
    "revision_intent": "coverage_conflict_balance",
    "evidence_schema": {
        "FOCUS_FIRE": {
            "positive": ["attack/firing evidence", "target consistency", "enemy damage"],
            "negative": ["movement dominates the whole segment"],
        }
    },
}

LF_CHANGELOG = [
    {
        "issue_type": "initial",
        "target_skills": ["FOCUS_FIRE"],
        "change": "created structured initial rules",
        "expected_effect": "provide interpretable single-label coverage",
    }
]

def lf_FOCUS_FIRE(segment: dict) -> dict:
    attack = stat(segment, "attack_ratio")
    same_target = stat(segment, "same_target_ratio")
    enemy_drop = stat(segment, "enemy_hp_drop_norm")

    attack_high = attack >= 0.55
    target_consistent = same_target >= 0.70
    enemy_damage_clear = enemy_drop >= 0.20

    match = attack_high and target_consistent and enemy_damage_clear
    score = clamp_score(attack, same_target, min(1.0, enemy_drop * 1.5))
    return result("FOCUS_FIRE", match, score, "high attack, consistent target, clear enemy damage")
```

Every LLM revision is requested to append exactly one `LF_CHANGELOG` entry describing the structured change.

Example dry run without LLM:

```bash
conda run -n SMAC python /data/hp/Skill_RL/new/code/skill/Label_function/iterate_label_functions.py \
  --task-config /data/hp/Skill_RL/new/code/src/config/tasks/marine-easy-expert.yaml \
  --skill-set marine_skills_5 \
  --episodes-per-map 100 \
  --segment-len 5 \
  --dry-run-llm
```

LLM defaults live in `skill/call_LLM/api.py`. Set the API key through the
environment rather than storing it in source code:

```bash
export DEEPSEEK_API_KEY="your-api-key"
```

`DEEPSEEK_MODEL`, `DEEPSEEK_BASE_URL`, and `DEEPSEEK_TIMEOUT_SECONDS` can also
be overridden through environment variables.

By default, real LLM runs first ask `deepseek-v4-pro` to generate the initial
`label_functions_temp.py`, then use the same model for conflict revisions.
Use `--skip-initial-llm` only if you intentionally want to start from the local seed script.
