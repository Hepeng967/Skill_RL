# Label Function V3 Plan

## Motivation

V2 keeps the skill set fixed and only asks the LLM to repair label functions.
This works well on expert data, where trajectories often have clean,
transferable behavior patterns. On medium and medium-replay data, many failed
or immature policy rollouts cannot be explained by the fixed skill set, causing
high abstain rates.

V3 keeps the V2 stats-based execution layer, but lets the LLM occasionally
review accumulated abstain evidence and decide whether the active skill set is
missing a coherent, behaviorally distinct skill.

## Core Principle

Final labeling remains deterministic:

```text
trajectory segment -> numeric stats -> LF code -> skill / abstain / conflict
```

Behavior summaries are not introduced as a second classifier. If used later,
they should only be prompt evidence for LLM understanding. The accepted output
is still Python LF code over numeric `segment["stats"]`.

## Buffers

V3 uses one main `failure_buffer`:

```python
{
    "index": int,
    "case": "abstain" | "conflict",
    "segment": dict,
    "labels": list[str],
}
```

Different review steps filter the same buffer:

```text
LF repair:       conflict + abstain cases
skill add review: abstain cases only
```

Accepted single-label examples are stored separately in recent outcomes and
used as replay examples to prevent regressions.

## Low-Frequency Reviews

V3 intentionally keeps LLM intervention sparse.

Current cadence:

```text
failure_revision_every = 20
skill_add_review_every = 20
skill_add_case_window = 0  # show all buffered abstain cases
max_skill_add_reviews = -1 # no review-count limit
max_new_skills_per_review = 1
```

The idea is to wait for enough abstain evidence before asking whether a missing
skill exists. A single abstain segment is not evidence for a new skill.

## LF Repair

This is inherited from V2.

When enough failure cases accumulate:

1. Choose representative conflict/abstain cases.
2. Choose recent single-label replay examples.
3. Ask the LLM to minimally revise existing LF code.
4. Accept only if:
   - selected counterexamples become single-label,
   - replay single-label examples preserve their labels,
   - recent-window objective does not decrease,
   - conflict and abstain counts do not increase,
   - single-label count does not decrease.

## Skill Addition Review

When enough abstain cases accumulate and the max review budget is not exhausted:

1. Select representative abstain cases from `failure_buffer`.
2. Provide current active skill labels and the full current LF source.
3. Ask the LLM to decide:
   - no new skill; refine existing rules only if needed,
   - add one coherent missing skill,
   - keep ambiguous/noisy behaviors as abstain.
4. If adding a skill, the LLM must:
   - add the skill label to the relevant `SKILL_SETS` entry,
   - add one LF function,
   - register it in `LABEL_FUNCTIONS`,
   - update metadata/changelog,
   - keep all logic deterministic and stats-based.

The prompt explicitly tells the LLM not to add a skill merely to reduce
abstain. The new skill must explain a repeated, behaviorally distinct pattern.

## Skill Addition Acceptance

After a proposed skill-add revision, V3 validates mechanically:

1. On the selected abstain cases, at least one case must become single-label.
2. Recent replay single-label examples must preserve labels.
3. Recent eval-window score must not decrease.
4. Conflict count on the eval set must not increase.
5. The active skill set must not grow by more than the allowed review budget.

If validation fails, the source is rolled back.

Accepted skill additions cause the current `failure_buffer` to be re-evaluated.
Cases that become single-label are removed. Remaining abstain/conflict cases stay
in the buffer.

## Skill Deletion / Merge

V3 first implementation does not perform hard deletion during the main loop.

Reason:

- rare skills may still be important for unseen tasks,
- delete/merge decisions are semantically ambiguous,
- frequent review would consume too many tokens.

Recommended later extension:

```text
One final skill-set review at the end:
  KEEP_ACTIVE / KEEP_DIAGNOSTIC / MERGE / DEACTIVATE
```

The first V3 code focuses on safe, low-frequency skill addition.

## Expected Story

V3 treats abstain cases as evidence:

```text
high abstain may mean:
  1. low-quality or noisy behavior that should remain masked,
  2. out-of-vocabulary behavior that needs a new skill,
  3. overly narrow existing LF rules.
```

The LLM makes the semantic decision. The code only collects evidence and checks
deterministic consistency.
