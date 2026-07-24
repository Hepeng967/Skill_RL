# Label Function Iteration V3

V3 is based on V2 and keeps the final labeler deterministic and stats-based.

Main addition:

```text
failure_buffer -> ordinary LF repair
failure_buffer abstain subset -> low-frequency skill-add review
```

The LLM may add at most a small number of new active skills when accumulated
abstain cases show a coherent, behaviorally distinct pattern. Accepted changes
must pass replay validation and cannot remove or reorder existing skills.

See [V3_PLAN.md](V3_PLAN.md) for the full design.

## Run One Task

```bash
bash /data/hp/Skill_RL/new/code/skill/Label_function_v3/bash_run_v3.sh
```

Useful overrides:

```bash
TASK_CONFIG=/data/hp/Skill_RL/new/code/src/config/tasks/marine-hard-medium-replay.yaml \
FAILURE_REVISION_EVERY=25 \
SKILL_ADD_REVIEW_EVERY=20 \
SKILL_ADD_CASE_WINDOW=0 \
MAX_SKILL_ADD_REVIEWS=-1 \
MAX_NEW_SKILLS_PER_REVIEW=1 \
bash /data/hp/Skill_RL/new/code/skill/Label_function_v3/bash_run_v3.sh
```

## Batch Run

```bash
cd /data/hp/Skill_RL/new/code/skill/Label_function_v3
./bash_batch_run.sh
./bash_batch_run.sh status
./bash_batch_run.sh list
```

Outputs are written to:

```text
/data/hp/Skill_RL/new/code/skill/Label_function_v3/runs/<timestamp>_..._v3/
```
