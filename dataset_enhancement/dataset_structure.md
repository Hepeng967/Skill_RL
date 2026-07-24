# Enhanced ODIS Dataset Structure

This directory mirrors the original dataset under each LF task namespace:

```text
dataset_enhancement/
  <lf_task_name>/
    <map>/
      <quality>/
        <run_name>/
          part_*.h5
```

Each enhanced HDF5 file keeps all original datasets and adds:

| Field | Shape | Dtype | Description |
|---|---|---|---|
| `skill_embedding` | `[episodes, max_t, embedding_dim]` | `float32` | Skill-name embedding assigned by LF segment label. |
| `skill_flag` | `[episodes, max_t, 1]` | `int64` | 1 when the current valid timestep starts a new skill segment, else 0. |
| `skill_id` | `[episodes, max_t, 1]` | `int64` | Diagnostic integer id for the assigned skill label. |

Special labels:

- `ABSTAIN`: no LF matched the segment.
- `CONFLICT`: more than one LF matched the segment.

HDF5 attributes include LF provenance:

- `enhanced_by_lf_path`
- `enhanced_by_lf_run_dir`
- `enhanced_by_task_config`
- `enhanced_lf_task_name`
- `enhanced_skill_set`
- `enhanced_segment_len`
- `enhanced_label_names_json`
- `enhanced_label_to_id_json`

## Manifest Summary

- Created UTC: `2026-06-18T20:17:52Z`
- Embedding backend: `hash`
- Embedding dim: `512`
- T5 model: `None`
- T5 device: `None`
- Source dataset root: `/data/hp/SKILL_RL/new/code/dataset`

## LF Runs

### stalker-zealot-medium-expert

- LF path: `/data/hp/SKILL_RL/new/code/skill/Label_function_v3/selected_runs_20260618_medium_expert_fix/2026-06-17_17-05-41_stalker-zealot-medium-expert_stalker_zealot_skills_5_v3/label_functions_temp.py`
- Run dir: `/data/hp/SKILL_RL/new/code/skill/Label_function_v3/selected_runs_20260618_medium_expert_fix/2026-06-17_17-05-41_stalker-zealot-medium-expert_stalker_zealot_skills_5_v3`
- Task config: `/data/hp/SKILL_RL/new/code/src/config/tasks/stalker-zealot-medium-expert.yaml`
- Maps: `2s3z, 2s4z, 3s5z`
- Qualities: `{"2s3z": "medium-expert", "2s4z": "medium-expert", "3s5z": "medium-expert"}`

### marine-easy-medium-expert

- LF path: `/data/hp/SKILL_RL/new/code/skill/Label_function_v3/selected_runs_20260618_medium_expert_fix/2026-06-17_17-05-49_marine-easy-medium-expert_marine_skills_5_v3/label_functions_temp.py`
- Run dir: `/data/hp/SKILL_RL/new/code/skill/Label_function_v3/selected_runs_20260618_medium_expert_fix/2026-06-17_17-05-49_marine-easy-medium-expert_marine_skills_5_v3`
- Task config: `/data/hp/SKILL_RL/new/code/src/config/tasks/marine-easy-medium-expert.yaml`
- Maps: `3m, 5m, 10m`
- Qualities: `{"3m": "medium-expert", "5m": "medium-expert", "10m": "medium-expert"}`

### marine-hard-medium-expert

- LF path: `/data/hp/SKILL_RL/new/code/skill/Label_function_v3/selected_runs_20260618_medium_expert_fix/2026-06-17_17-05-49_marine-hard-medium-expert_marine_skills_5_v3/label_functions_temp.py`
- Run dir: `/data/hp/SKILL_RL/new/code/skill/Label_function_v3/selected_runs_20260618_medium_expert_fix/2026-06-17_17-05-49_marine-hard-medium-expert_marine_skills_5_v3`
- Task config: `/data/hp/SKILL_RL/new/code/src/config/tasks/marine-hard-medium-expert.yaml`
- Maps: `3m, 5m_vs_6m, 9m_vs_10m`
- Qualities: `{"3m": "medium-expert", "5m_vs_6m": "medium-expert", "9m_vs_10m": "medium-expert"}`

## Enhanced Files

- `/data/hp/SKILL_RL/new/code/dataset_enhancement/stalker-zealot-medium-expert/2s3z/medium/qmix_2022-04-25_01-33-31/part_0.h5`
  - source: `/data/hp/SKILL_RL/new/code/dataset/2s3z/medium/qmix_2022-04-25_01-33-31/part_0.h5`
  - lf: `/data/hp/SKILL_RL/new/code/skill/Label_function_v3/selected_runs_20260618_medium_expert_fix/2026-06-17_17-05-41_stalker-zealot-medium-expert_stalker_zealot_skills_5_v3/label_functions_temp.py`
  - counts: `{"FORMATION_ADVANCE": 2004, "GROUPING_COORDINATION": 11089, "FOCUS_FIRE": 4777, "FRONTLINE_BACKLINE_ENGAGE": 723, "CLEANUP_EXECUTION": 42, "ABSTAIN": 127, "CONFLICT": 101}`
- `/data/hp/SKILL_RL/new/code/dataset_enhancement/stalker-zealot-medium-expert/2s3z/expert/qmix_2022-04-02_14-48-43/part_0.h5`
  - source: `/data/hp/SKILL_RL/new/code/dataset/2s3z/expert/qmix_2022-04-02_14-48-43/part_0.h5`
  - lf: `/data/hp/SKILL_RL/new/code/skill/Label_function_v3/selected_runs_20260618_medium_expert_fix/2026-06-17_17-05-41_stalker-zealot-medium-expert_stalker_zealot_skills_5_v3/label_functions_temp.py`
  - counts: `{"FORMATION_ADVANCE": 2005, "GROUPING_COORDINATION": 10293, "FOCUS_FIRE": 5673, "FRONTLINE_BACKLINE_ENGAGE": 138, "ABSTAIN": 973, "CLEANUP_EXECUTION": 62, "CONFLICT": 70}`
- `/data/hp/SKILL_RL/new/code/dataset_enhancement/stalker-zealot-medium-expert/2s4z/medium/qmix_2022-04-25_01-32-31/part_0.h5`
  - source: `/data/hp/SKILL_RL/new/code/dataset/2s4z/medium/qmix_2022-04-25_01-32-31/part_0.h5`
  - lf: `/data/hp/SKILL_RL/new/code/skill/Label_function_v3/selected_runs_20260618_medium_expert_fix/2026-06-17_17-05-41_stalker-zealot-medium-expert_stalker_zealot_skills_5_v3/label_functions_temp.py`
  - counts: `{"FORMATION_ADVANCE": 2000, "GROUPING_COORDINATION": 11437, "FOCUS_FIRE": 5323, "FRONTLINE_BACKLINE_ENGAGE": 292, "ABSTAIN": 167, "CONFLICT": 59, "CLEANUP_EXECUTION": 33}`
- `/data/hp/SKILL_RL/new/code/dataset_enhancement/stalker-zealot-medium-expert/2s4z/expert/qmix_2022-04-21_01-49-45/part_0.h5`
  - source: `/data/hp/SKILL_RL/new/code/dataset/2s4z/expert/qmix_2022-04-21_01-49-45/part_0.h5`
  - lf: `/data/hp/SKILL_RL/new/code/skill/Label_function_v3/selected_runs_20260618_medium_expert_fix/2026-06-17_17-05-41_stalker-zealot-medium-expert_stalker_zealot_skills_5_v3/label_functions_temp.py`
  - counts: `{"FORMATION_ADVANCE": 2011, "GROUPING_COORDINATION": 12917, "FOCUS_FIRE": 4516, "ABSTAIN": 474, "FRONTLINE_BACKLINE_ENGAGE": 271, "CONFLICT": 168, "CLEANUP_EXECUTION": 88}`
- `/data/hp/SKILL_RL/new/code/dataset_enhancement/stalker-zealot-medium-expert/3s5z/medium/qmix_2022-04-25_01-36-00/part_0.h5`
  - source: `/data/hp/SKILL_RL/new/code/dataset/3s5z/medium/qmix_2022-04-25_01-36-00/part_0.h5`
  - lf: `/data/hp/SKILL_RL/new/code/skill/Label_function_v3/selected_runs_20260618_medium_expert_fix/2026-06-17_17-05-41_stalker-zealot-medium-expert_stalker_zealot_skills_5_v3/label_functions_temp.py`
  - counts: `{"FORMATION_ADVANCE": 2004, "GROUPING_COORDINATION": 18176, "FOCUS_FIRE": 5268, "CLEANUP_EXECUTION": 37, "ABSTAIN": 1048, "FRONTLINE_BACKLINE_ENGAGE": 319, "CONFLICT": 357}`
- `/data/hp/SKILL_RL/new/code/dataset_enhancement/stalker-zealot-medium-expert/3s5z/expert/qmix_2022-04-02_15-07-12/part_0.h5`
  - source: `/data/hp/SKILL_RL/new/code/dataset/3s5z/expert/qmix_2022-04-02_15-07-12/part_0.h5`
  - lf: `/data/hp/SKILL_RL/new/code/skill/Label_function_v3/selected_runs_20260618_medium_expert_fix/2026-06-17_17-05-41_stalker-zealot-medium-expert_stalker_zealot_skills_5_v3/label_functions_temp.py`
  - counts: `{"FORMATION_ADVANCE": 2063, "GROUPING_COORDINATION": 15547, "FOCUS_FIRE": 4240, "ABSTAIN": 2198, "CONFLICT": 132, "FRONTLINE_BACKLINE_ENGAGE": 219, "CLEANUP_EXECUTION": 54}`
- `/data/hp/SKILL_RL/new/code/dataset_enhancement/marine-easy-medium-expert/3m/medium/qmix_2022-04-03_12-49-45/part_0.h5`
  - source: `/data/hp/SKILL_RL/new/code/dataset/3m/medium/qmix_2022-04-03_12-49-45/part_0.h5`
  - lf: `/data/hp/SKILL_RL/new/code/skill/Label_function_v3/selected_runs_20260618_medium_expert_fix/2026-06-17_17-05-49_marine-easy-medium-expert_marine_skills_5_v3/label_functions_temp.py`
  - counts: `{"INITIAL_FORMING_ADVANCE": 2357, "COMBAT_ADVANCE": 1568, "FOCUS_FIRE": 5637, "DISPERSE_LINEUP": 658, "HIT_AND_RUN": 328, "ABSTAIN": 95, "GROUPING_REGROUP": 87, "COMBAT_PUSH": 39, "CONFLICT": 4, "SPREAD_FIRE": 121}`
- `/data/hp/SKILL_RL/new/code/dataset_enhancement/marine-easy-medium-expert/3m/expert/qmix_2022-04-01_20-04-33/part_0.h5`
  - source: `/data/hp/SKILL_RL/new/code/dataset/3m/expert/qmix_2022-04-01_20-04-33/part_0.h5`
  - lf: `/data/hp/SKILL_RL/new/code/skill/Label_function_v3/selected_runs_20260618_medium_expert_fix/2026-06-17_17-05-49_marine-easy-medium-expert_marine_skills_5_v3/label_functions_temp.py`
  - counts: `{"INITIAL_FORMING_ADVANCE": 2011, "FOCUS_FIRE": 6184, "HIT_AND_RUN": 402, "DISPERSE_LINEUP": 76, "GROUPING_REGROUP": 29, "ABSTAIN": 137, "COMBAT_ADVANCE": 71, "CONFLICT": 19, "COMBAT_PUSH": 41}`
- `/data/hp/SKILL_RL/new/code/dataset_enhancement/marine-easy-medium-expert/5m/medium/qmix_2022-04-03_12-56-49/part_0.h5`
  - source: `/data/hp/SKILL_RL/new/code/dataset/5m/medium/qmix_2022-04-03_12-56-49/part_0.h5`
  - lf: `/data/hp/SKILL_RL/new/code/skill/Label_function_v3/selected_runs_20260618_medium_expert_fix/2026-06-17_17-05-49_marine-easy-medium-expert_marine_skills_5_v3/label_functions_temp.py`
  - counts: `{"INITIAL_FORMING_ADVANCE": 2000, "FOCUS_FIRE": 8369, "SPREAD_FIRE": 133, "HIT_AND_RUN": 355, "COMBAT_ADVANCE": 34, "ABSTAIN": 2}`
- `/data/hp/SKILL_RL/new/code/dataset_enhancement/marine-easy-medium-expert/5m/expert/qmix_2022-04-01_20-04-46/part_0.h5`
  - source: `/data/hp/SKILL_RL/new/code/dataset/5m/expert/qmix_2022-04-01_20-04-46/part_0.h5`
  - lf: `/data/hp/SKILL_RL/new/code/skill/Label_function_v3/selected_runs_20260618_medium_expert_fix/2026-06-17_17-05-49_marine-easy-medium-expert_marine_skills_5_v3/label_functions_temp.py`
  - counts: `{"INITIAL_FORMING_ADVANCE": 2000, "FOCUS_FIRE": 6825, "ABSTAIN": 383, "HIT_AND_RUN": 533, "CONFLICT": 134, "SPREAD_FIRE": 92, "COMBAT_ADVANCE": 92, "DISPERSE_LINEUP": 24, "GROUPING_REGROUP": 40, "COMBAT_PUSH": 23}`
- `/data/hp/SKILL_RL/new/code/dataset_enhancement/marine-easy-medium-expert/10m/medium/qmix_2022-04-03_21-23-19/part_0.h5`
  - source: `/data/hp/SKILL_RL/new/code/dataset/10m/medium/qmix_2022-04-03_21-23-19/part_0.h5`
  - lf: `/data/hp/SKILL_RL/new/code/skill/Label_function_v3/selected_runs_20260618_medium_expert_fix/2026-06-17_17-05-49_marine-easy-medium-expert_marine_skills_5_v3/label_functions_temp.py`
  - counts: `{"INITIAL_FORMING_ADVANCE": 4787, "FOCUS_FIRE": 5551, "SPREAD_FIRE": 3035, "HIT_AND_RUN": 738, "ABSTAIN": 311, "COMBAT_ADVANCE": 224, "COMBAT_PUSH": 231, "GROUPING_REGROUP": 141, "DISPERSE_LINEUP": 195, "CONFLICT": 1}`
- `/data/hp/SKILL_RL/new/code/dataset_enhancement/marine-easy-medium-expert/10m/expert/qmix_2022-04-01_20-05-00/part_0.h5`
  - source: `/data/hp/SKILL_RL/new/code/dataset/10m/expert/qmix_2022-04-01_20-05-00/part_0.h5`
  - lf: `/data/hp/SKILL_RL/new/code/skill/Label_function_v3/selected_runs_20260618_medium_expert_fix/2026-06-17_17-05-49_marine-easy-medium-expert_marine_skills_5_v3/label_functions_temp.py`
  - counts: `{"INITIAL_FORMING_ADVANCE": 2050, "SPREAD_FIRE": 2633, "FOCUS_FIRE": 4685, "HIT_AND_RUN": 1204, "ABSTAIN": 209, "COMBAT_ADVANCE": 310, "DISPERSE_LINEUP": 74, "CONFLICT": 10, "COMBAT_PUSH": 62, "GROUPING_REGROUP": 4}`
- `/data/hp/SKILL_RL/new/code/dataset_enhancement/marine-hard-medium-expert/3m/medium/qmix_2022-04-03_12-49-45/part_0.h5`
  - source: `/data/hp/SKILL_RL/new/code/dataset/3m/medium/qmix_2022-04-03_12-49-45/part_0.h5`
  - lf: `/data/hp/SKILL_RL/new/code/skill/Label_function_v3/selected_runs_20260618_medium_expert_fix/2026-06-17_17-05-49_marine-hard-medium-expert_marine_skills_5_v3/label_functions_temp.py`
  - counts: `{"ABSTAIN": 2671, "FOCUS_FIRE": 4502, "HIT_AND_RUN": 1208, "DISPERSE_LINEUP": 1253, "INITIAL_FORMING_ADVANCE": 870, "MULTI_TARGET_ATTACK": 382, "RETREAT": 6, "GROUPING_REGROUP": 2}`
- `/data/hp/SKILL_RL/new/code/dataset_enhancement/marine-hard-medium-expert/3m/expert/qmix_2022-04-01_20-04-33/part_0.h5`
  - source: `/data/hp/SKILL_RL/new/code/dataset/3m/expert/qmix_2022-04-01_20-04-33/part_0.h5`
  - lf: `/data/hp/SKILL_RL/new/code/skill/Label_function_v3/selected_runs_20260618_medium_expert_fix/2026-06-17_17-05-49_marine-hard-medium-expert_marine_skills_5_v3/label_functions_temp.py`
  - counts: `{"ABSTAIN": 3379, "FOCUS_FIRE": 4142, "DISPERSE_LINEUP": 1080, "HIT_AND_RUN": 294, "GROUPING_REGROUP": 7, "CONFLICT": 55, "INITIAL_FORMING_ADVANCE": 8, "MULTI_TARGET_ATTACK": 5}`
- `/data/hp/SKILL_RL/new/code/dataset_enhancement/marine-hard-medium-expert/5m_vs_6m/medium/qmix_2022-04-04_14-59-49/part_0.h5`
  - source: `/data/hp/SKILL_RL/new/code/dataset/5m_vs_6m/medium/qmix_2022-04-04_14-59-49/part_0.h5`
  - lf: `/data/hp/SKILL_RL/new/code/skill/Label_function_v3/selected_runs_20260618_medium_expert_fix/2026-06-17_17-05-49_marine-hard-medium-expert_marine_skills_5_v3/label_functions_temp.py`
  - counts: `{"DISPERSE_LINEUP": 2375, "FOCUS_FIRE": 7504, "HIT_AND_RUN": 206, "ABSTAIN": 781, "GROUPING_REGROUP": 6, "MULTI_TARGET_ATTACK": 44, "INITIAL_FORMING_ADVANCE": 61, "CONFLICT": 31, "RETREAT": 3}`
- `/data/hp/SKILL_RL/new/code/dataset_enhancement/marine-hard-medium-expert/5m_vs_6m/expert/qmix_2022-04-01_20-05-08/part_0.h5`
  - source: `/data/hp/SKILL_RL/new/code/dataset/5m_vs_6m/expert/qmix_2022-04-01_20-05-08/part_0.h5`
  - lf: `/data/hp/SKILL_RL/new/code/skill/Label_function_v3/selected_runs_20260618_medium_expert_fix/2026-06-17_17-05-49_marine-hard-medium-expert_marine_skills_5_v3/label_functions_temp.py`
  - counts: `{"DISPERSE_LINEUP": 2708, "FOCUS_FIRE": 5805, "ABSTAIN": 2359, "HIT_AND_RUN": 703, "CONFLICT": 6, "GROUPING_REGROUP": 15, "MULTI_TARGET_ATTACK": 9}`
- `/data/hp/SKILL_RL/new/code/dataset_enhancement/marine-hard-medium-expert/9m_vs_10m/medium/qmix_2022-04-05_15-13-31/part_0.h5`
  - source: `/data/hp/SKILL_RL/new/code/dataset/9m_vs_10m/medium/qmix_2022-04-05_15-13-31/part_0.h5`
  - lf: `/data/hp/SKILL_RL/new/code/skill/Label_function_v3/selected_runs_20260618_medium_expert_fix/2026-06-17_17-05-49_marine-hard-medium-expert_marine_skills_5_v3/label_functions_temp.py`
  - counts: `{"DISPERSE_LINEUP": 2468, "FOCUS_FIRE": 4680, "ABSTAIN": 1701, "MULTI_TARGET_ATTACK": 4253, "HIT_AND_RUN": 265, "INITIAL_FORMING_ADVANCE": 442, "CONFLICT": 12, "RETREAT": 14, "GROUPING_REGROUP": 1}`
- `/data/hp/SKILL_RL/new/code/dataset_enhancement/marine-hard-medium-expert/9m_vs_10m/expert/qmix_2022-04-02_14-47-27/part_0.h5`
  - source: `/data/hp/SKILL_RL/new/code/dataset/9m_vs_10m/expert/qmix_2022-04-02_14-47-27/part_0.h5`
  - lf: `/data/hp/SKILL_RL/new/code/skill/Label_function_v3/selected_runs_20260618_medium_expert_fix/2026-06-17_17-05-49_marine-hard-medium-expert_marine_skills_5_v3/label_functions_temp.py`
  - counts: `{"ABSTAIN": 6565, "MULTI_TARGET_ATTACK": 2062, "HIT_AND_RUN": 1372, "FOCUS_FIRE": 1625, "DISPERSE_LINEUP": 584, "GROUPING_REGROUP": 124, "INITIAL_FORMING_ADVANCE": 15, "CONFLICT": 3, "RETREAT": 2}`
