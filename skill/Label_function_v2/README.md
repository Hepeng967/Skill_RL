# Label Function Iteration V2

V2 keeps the original code structure but changes the revision loop so the LF set
is pushed toward an exactly-one skill partition:

1. Run the current LF set on trajectory segments.
2. Store every `conflict` and `abstain` as a counterexample.
3. Every `--failure-revision-every` failures, send only a compact representative
   batch of `--failure-case-window` counterexamples to the LLM.
4. Keep a small replay set of prior single-label segments.
5. Accept the LLM revision only if:
   - counterexamples become single labels,
   - replay single labels are preserved,
   - recent-window conflict and abstain counts do not increase,
   - recent-window single count does not decrease.

This is stricter than V1 but avoids sending every failed segment to the LLM.

Run:

```bash
bash /data/hp/Skill_RL/new/code/skill/Label_function_v2/bash_run_v2.sh
```

Lower-token debug run:

```bash
SKIP_INITIAL_LLM=1 \
FAILURE_REVISION_EVERY=100 \
FAILURE_CASE_WINDOW=4 \
REPLAY_CASE_WINDOW=6 \
bash /data/hp/Skill_RL/new/code/skill/Label_function_v2/bash_run_v2.sh
```

Stricter / more aggressive run:

```bash
FAILURE_REVISION_EVERY=10 \
FAILURE_CASE_WINDOW=6 \
REPLAY_CASE_WINDOW=10 \
bash /data/hp/Skill_RL/new/code/skill/Label_function_v2/bash_run_v2.sh
```

Outputs are written to:

```text
/data/hp/Skill_RL/new/code/skill/Label_function_v2/runs/<timestamp>_..._v2/
```

Important files:

- `iteration_metrics.jsonl`: coverage/single/conflict/abstain/objective over time.
- `conflict_cases.jsonl`: conflict counterexamples.
- `abstain_cases.jsonl`: abstain counterexamples.
- `label_functions_temp.py`: final accepted LF code.
- `label_functions_checkpoint_XX.py`: periodic checkpoints.
