# SMAC Dataset Dimension Semantics

Dataset root: `/data/hp/Skill_RL/new/code/dataset`

This file maps every `obs`, `state`, and `action` dimension in the H5 offline dataset to its SMAC meaning.

Verified against SMAC environment source: `/home/hp/smac/smac/env/starcraft2/starcraft2.py`
Map parameters source: `/home/hp/smac/smac/env/starcraft2/maps/smac_maps.py`

## Global Assumptions

- `obs` order: `move_feats -> enemy_feats -> ally_feats -> own_feats`.
- `state` order: `ally_state -> enemy_state -> last_action_state`.
- `state_last_action=True`; `state_timestep_number=False`.
- `obs_last_action=False`; `obs_pathing_grid=False`; `obs_terrain_height=False`; `obs_timestep_number=False`.
- Index ranges are half-open: `[start, end)`.
- In `obs`, enemy `available` is copied from `avail_actions[6 + enemy_id]`, so it means the corresponding attack action is available, not merely visible.

## Task Summary

| task | n_agents | n_enemies | n_actions | obs_dim | state_dim | description |
| --- | --- | --- | --- | --- | --- | --- |
| 10m | 10 | 10 | 16 | 100 | 230 | 10 allied Marines vs 10 enemy Marines |
| 2s3z | 5 | 5 | 11 | 80 | 120 | 2 allied Stalkers and 3 allied Zealots vs 2 enemy Stalkers and 3 enemy Zealots |
| 2s4z | 6 | 6 | 12 | 96 | 150 | 2 allied Stalkers and 4 allied Zealots vs 2 enemy Stalkers and 4 enemy Zealots |
| 3m | 3 | 3 | 9 | 30 | 48 | 3 allied Marines vs 3 enemy Marines |
| 3s5z | 8 | 8 | 14 | 128 | 216 | 3 allied Stalkers and 5 allied Zealots vs 3 enemy Stalkers and 5 enemy Zealots |
| 5m | 5 | 5 | 11 | 50 | 90 | 5 allied Marines vs 5 enemy Marines |
| 5m_vs_6m | 5 | 6 | 12 | 55 | 98 | 5 allied Marines vs 6 enemy Marines |
| 8m | 8 | 8 | 14 | 80 | 168 | 8 allied Marines vs 8 enemy Marines |
| 9m_vs_10m | 9 | 10 | 16 | 95 | 210 | 9 allied Marines vs 10 enemy Marines |

## 10m

10 allied Marines vs 10 enemy Marines

Shape source: `10m/expert/qmix_2022-04-01_20-05-00/part_0.h5`

### Action Dimensions

| action_id | name | meaning |
| --- | --- | --- |
| 0 | no-op | no-op; usually only available for dead units |
| 1 | stop | stop |
| 2 | move_north | move_north |
| 3 | move_south | move_south |
| 4 | move_east | move_east |
| 5 | move_west | move_west |
| 6 | attack_enemy_0 | attack enemy unit 0 |
| 7 | attack_enemy_1 | attack enemy unit 1 |
| 8 | attack_enemy_2 | attack enemy unit 2 |
| 9 | attack_enemy_3 | attack enemy unit 3 |
| 10 | attack_enemy_4 | attack enemy unit 4 |
| 11 | attack_enemy_5 | attack enemy unit 5 |
| 12 | attack_enemy_6 | attack enemy unit 6 |
| 13 | attack_enemy_7 | attack enemy unit 7 |
| 14 | attack_enemy_8 | attack enemy unit 8 |
| 15 | attack_enemy_9 | attack enemy unit 9 |

### Observation Ranges

| component | range | dim | per_entity_dim |
| --- | --- | --- | --- |
| move_feats | [0, 4] | 4 |  |
| enemy_feats | [4, 54] | 50 | 5 |
| ally_feats | [54, 99] | 45 | 5 |
| own_feats | [99, 100] | 1 |  |

Observation feature names by index:

| index | name | group | meaning |
| --- | --- | --- | --- |
| 0 | move_north | move_feats | whether this movement direction is currently available for this observing agent |
| 1 | move_south | move_feats | whether this movement direction is currently available for this observing agent |
| 2 | move_east | move_feats | whether this movement direction is currently available for this observing agent |
| 3 | move_west | move_feats | whether this movement direction is currently available for this observing agent |
| 4 | enemy_0_available | enemy_feats | whether the corresponding attack action is currently available for this agent, i.e. the enemy is alive and in shooting range |
| 5 | enemy_0_distance | enemy_feats | normalized distance from this agent to the enemy |
| 6 | enemy_0_rel_x | enemy_feats | enemy x position relative to this agent, normalized by sight range |
| 7 | enemy_0_rel_y | enemy_feats | enemy y position relative to this agent, normalized by sight range |
| 8 | enemy_0_health | enemy_feats | enemy health fraction |
| 9 | enemy_1_available | enemy_feats | whether the corresponding attack action is currently available for this agent, i.e. the enemy is alive and in shooting range |
| 10 | enemy_1_distance | enemy_feats | normalized distance from this agent to the enemy |
| 11 | enemy_1_rel_x | enemy_feats | enemy x position relative to this agent, normalized by sight range |
| 12 | enemy_1_rel_y | enemy_feats | enemy y position relative to this agent, normalized by sight range |
| 13 | enemy_1_health | enemy_feats | enemy health fraction |
| 14 | enemy_2_available | enemy_feats | whether the corresponding attack action is currently available for this agent, i.e. the enemy is alive and in shooting range |
| 15 | enemy_2_distance | enemy_feats | normalized distance from this agent to the enemy |
| 16 | enemy_2_rel_x | enemy_feats | enemy x position relative to this agent, normalized by sight range |
| 17 | enemy_2_rel_y | enemy_feats | enemy y position relative to this agent, normalized by sight range |
| 18 | enemy_2_health | enemy_feats | enemy health fraction |
| 19 | enemy_3_available | enemy_feats | whether the corresponding attack action is currently available for this agent, i.e. the enemy is alive and in shooting range |
| 20 | enemy_3_distance | enemy_feats | normalized distance from this agent to the enemy |
| 21 | enemy_3_rel_x | enemy_feats | enemy x position relative to this agent, normalized by sight range |
| 22 | enemy_3_rel_y | enemy_feats | enemy y position relative to this agent, normalized by sight range |
| 23 | enemy_3_health | enemy_feats | enemy health fraction |
| 24 | enemy_4_available | enemy_feats | whether the corresponding attack action is currently available for this agent, i.e. the enemy is alive and in shooting range |
| 25 | enemy_4_distance | enemy_feats | normalized distance from this agent to the enemy |
| 26 | enemy_4_rel_x | enemy_feats | enemy x position relative to this agent, normalized by sight range |
| 27 | enemy_4_rel_y | enemy_feats | enemy y position relative to this agent, normalized by sight range |
| 28 | enemy_4_health | enemy_feats | enemy health fraction |
| 29 | enemy_5_available | enemy_feats | whether the corresponding attack action is currently available for this agent, i.e. the enemy is alive and in shooting range |
| 30 | enemy_5_distance | enemy_feats | normalized distance from this agent to the enemy |
| 31 | enemy_5_rel_x | enemy_feats | enemy x position relative to this agent, normalized by sight range |
| 32 | enemy_5_rel_y | enemy_feats | enemy y position relative to this agent, normalized by sight range |
| 33 | enemy_5_health | enemy_feats | enemy health fraction |
| 34 | enemy_6_available | enemy_feats | whether the corresponding attack action is currently available for this agent, i.e. the enemy is alive and in shooting range |
| 35 | enemy_6_distance | enemy_feats | normalized distance from this agent to the enemy |
| 36 | enemy_6_rel_x | enemy_feats | enemy x position relative to this agent, normalized by sight range |
| 37 | enemy_6_rel_y | enemy_feats | enemy y position relative to this agent, normalized by sight range |
| 38 | enemy_6_health | enemy_feats | enemy health fraction |
| 39 | enemy_7_available | enemy_feats | whether the corresponding attack action is currently available for this agent, i.e. the enemy is alive and in shooting range |
| 40 | enemy_7_distance | enemy_feats | normalized distance from this agent to the enemy |
| 41 | enemy_7_rel_x | enemy_feats | enemy x position relative to this agent, normalized by sight range |
| 42 | enemy_7_rel_y | enemy_feats | enemy y position relative to this agent, normalized by sight range |
| 43 | enemy_7_health | enemy_feats | enemy health fraction |
| 44 | enemy_8_available | enemy_feats | whether the corresponding attack action is currently available for this agent, i.e. the enemy is alive and in shooting range |
| 45 | enemy_8_distance | enemy_feats | normalized distance from this agent to the enemy |
| 46 | enemy_8_rel_x | enemy_feats | enemy x position relative to this agent, normalized by sight range |
| 47 | enemy_8_rel_y | enemy_feats | enemy y position relative to this agent, normalized by sight range |
| 48 | enemy_8_health | enemy_feats | enemy health fraction |
| 49 | enemy_9_available | enemy_feats | whether the corresponding attack action is currently available for this agent, i.e. the enemy is alive and in shooting range |
| 50 | enemy_9_distance | enemy_feats | normalized distance from this agent to the enemy |
| 51 | enemy_9_rel_x | enemy_feats | enemy x position relative to this agent, normalized by sight range |
| 52 | enemy_9_rel_y | enemy_feats | enemy y position relative to this agent, normalized by sight range |
| 53 | enemy_9_health | enemy_feats | enemy health fraction |
| 54 | ally_slot_0_visible | ally_feats | whether this other allied unit is visible to the observing agent |
| 55 | ally_slot_0_distance | ally_feats | normalized distance from this agent to the ally |
| 56 | ally_slot_0_rel_x | ally_feats | ally x position relative to this agent, normalized by sight range |
| 57 | ally_slot_0_rel_y | ally_feats | ally y position relative to this agent, normalized by sight range |
| 58 | ally_slot_0_health | ally_feats | ally health fraction |
| 59 | ally_slot_1_visible | ally_feats | whether this other allied unit is visible to the observing agent |
| 60 | ally_slot_1_distance | ally_feats | normalized distance from this agent to the ally |
| 61 | ally_slot_1_rel_x | ally_feats | ally x position relative to this agent, normalized by sight range |
| 62 | ally_slot_1_rel_y | ally_feats | ally y position relative to this agent, normalized by sight range |
| 63 | ally_slot_1_health | ally_feats | ally health fraction |
| 64 | ally_slot_2_visible | ally_feats | whether this other allied unit is visible to the observing agent |
| 65 | ally_slot_2_distance | ally_feats | normalized distance from this agent to the ally |
| 66 | ally_slot_2_rel_x | ally_feats | ally x position relative to this agent, normalized by sight range |
| 67 | ally_slot_2_rel_y | ally_feats | ally y position relative to this agent, normalized by sight range |
| 68 | ally_slot_2_health | ally_feats | ally health fraction |
| 69 | ally_slot_3_visible | ally_feats | whether this other allied unit is visible to the observing agent |
| 70 | ally_slot_3_distance | ally_feats | normalized distance from this agent to the ally |
| 71 | ally_slot_3_rel_x | ally_feats | ally x position relative to this agent, normalized by sight range |
| 72 | ally_slot_3_rel_y | ally_feats | ally y position relative to this agent, normalized by sight range |
| 73 | ally_slot_3_health | ally_feats | ally health fraction |
| 74 | ally_slot_4_visible | ally_feats | whether this other allied unit is visible to the observing agent |
| 75 | ally_slot_4_distance | ally_feats | normalized distance from this agent to the ally |
| 76 | ally_slot_4_rel_x | ally_feats | ally x position relative to this agent, normalized by sight range |
| 77 | ally_slot_4_rel_y | ally_feats | ally y position relative to this agent, normalized by sight range |
| 78 | ally_slot_4_health | ally_feats | ally health fraction |
| 79 | ally_slot_5_visible | ally_feats | whether this other allied unit is visible to the observing agent |
| 80 | ally_slot_5_distance | ally_feats | normalized distance from this agent to the ally |
| 81 | ally_slot_5_rel_x | ally_feats | ally x position relative to this agent, normalized by sight range |
| 82 | ally_slot_5_rel_y | ally_feats | ally y position relative to this agent, normalized by sight range |
| 83 | ally_slot_5_health | ally_feats | ally health fraction |
| 84 | ally_slot_6_visible | ally_feats | whether this other allied unit is visible to the observing agent |
| 85 | ally_slot_6_distance | ally_feats | normalized distance from this agent to the ally |
| 86 | ally_slot_6_rel_x | ally_feats | ally x position relative to this agent, normalized by sight range |
| 87 | ally_slot_6_rel_y | ally_feats | ally y position relative to this agent, normalized by sight range |
| 88 | ally_slot_6_health | ally_feats | ally health fraction |
| 89 | ally_slot_7_visible | ally_feats | whether this other allied unit is visible to the observing agent |
| 90 | ally_slot_7_distance | ally_feats | normalized distance from this agent to the ally |
| 91 | ally_slot_7_rel_x | ally_feats | ally x position relative to this agent, normalized by sight range |
| 92 | ally_slot_7_rel_y | ally_feats | ally y position relative to this agent, normalized by sight range |
| 93 | ally_slot_7_health | ally_feats | ally health fraction |
| 94 | ally_slot_8_visible | ally_feats | whether this other allied unit is visible to the observing agent |
| 95 | ally_slot_8_distance | ally_feats | normalized distance from this agent to the ally |
| 96 | ally_slot_8_rel_x | ally_feats | ally x position relative to this agent, normalized by sight range |
| 97 | ally_slot_8_rel_y | ally_feats | ally y position relative to this agent, normalized by sight range |
| 98 | ally_slot_8_health | ally_feats | ally health fraction |
| 99 | own_health | own_feats | this agent's health fraction |

### State Ranges

| component | range | dim | per_entity_dim |
| --- | --- | --- | --- |
| ally_state | [0, 40] | 40 | 4 |
| enemy_state | [40, 70] | 30 | 3 |
| last_action_state | [70, 230] | 160 | 16 |

State feature names by index:

| index | name | group | meaning |
| --- | --- | --- | --- |
| 0 | ally_0_health | ally_state | ally health fraction |
| 1 | ally_0_weapon_cooldown | ally_state | ally weapon cooldown / energy-like combat feature |
| 2 | ally_0_rel_x | ally_state | ally x position relative to map center, normalized by max map x distance |
| 3 | ally_0_rel_y | ally_state | ally y position relative to map center, normalized by max map y distance |
| 4 | ally_1_health | ally_state | ally health fraction |
| 5 | ally_1_weapon_cooldown | ally_state | ally weapon cooldown / energy-like combat feature |
| 6 | ally_1_rel_x | ally_state | ally x position relative to map center, normalized by max map x distance |
| 7 | ally_1_rel_y | ally_state | ally y position relative to map center, normalized by max map y distance |
| 8 | ally_2_health | ally_state | ally health fraction |
| 9 | ally_2_weapon_cooldown | ally_state | ally weapon cooldown / energy-like combat feature |
| 10 | ally_2_rel_x | ally_state | ally x position relative to map center, normalized by max map x distance |
| 11 | ally_2_rel_y | ally_state | ally y position relative to map center, normalized by max map y distance |
| 12 | ally_3_health | ally_state | ally health fraction |
| 13 | ally_3_weapon_cooldown | ally_state | ally weapon cooldown / energy-like combat feature |
| 14 | ally_3_rel_x | ally_state | ally x position relative to map center, normalized by max map x distance |
| 15 | ally_3_rel_y | ally_state | ally y position relative to map center, normalized by max map y distance |
| 16 | ally_4_health | ally_state | ally health fraction |
| 17 | ally_4_weapon_cooldown | ally_state | ally weapon cooldown / energy-like combat feature |
| 18 | ally_4_rel_x | ally_state | ally x position relative to map center, normalized by max map x distance |
| 19 | ally_4_rel_y | ally_state | ally y position relative to map center, normalized by max map y distance |
| 20 | ally_5_health | ally_state | ally health fraction |
| 21 | ally_5_weapon_cooldown | ally_state | ally weapon cooldown / energy-like combat feature |
| 22 | ally_5_rel_x | ally_state | ally x position relative to map center, normalized by max map x distance |
| 23 | ally_5_rel_y | ally_state | ally y position relative to map center, normalized by max map y distance |
| 24 | ally_6_health | ally_state | ally health fraction |
| 25 | ally_6_weapon_cooldown | ally_state | ally weapon cooldown / energy-like combat feature |
| 26 | ally_6_rel_x | ally_state | ally x position relative to map center, normalized by max map x distance |
| 27 | ally_6_rel_y | ally_state | ally y position relative to map center, normalized by max map y distance |
| 28 | ally_7_health | ally_state | ally health fraction |
| 29 | ally_7_weapon_cooldown | ally_state | ally weapon cooldown / energy-like combat feature |
| 30 | ally_7_rel_x | ally_state | ally x position relative to map center, normalized by max map x distance |
| 31 | ally_7_rel_y | ally_state | ally y position relative to map center, normalized by max map y distance |
| 32 | ally_8_health | ally_state | ally health fraction |
| 33 | ally_8_weapon_cooldown | ally_state | ally weapon cooldown / energy-like combat feature |
| 34 | ally_8_rel_x | ally_state | ally x position relative to map center, normalized by max map x distance |
| 35 | ally_8_rel_y | ally_state | ally y position relative to map center, normalized by max map y distance |
| 36 | ally_9_health | ally_state | ally health fraction |
| 37 | ally_9_weapon_cooldown | ally_state | ally weapon cooldown / energy-like combat feature |
| 38 | ally_9_rel_x | ally_state | ally x position relative to map center, normalized by max map x distance |
| 39 | ally_9_rel_y | ally_state | ally y position relative to map center, normalized by max map y distance |
| 40 | enemy_0_health | enemy_state | enemy health fraction |
| 41 | enemy_0_rel_x | enemy_state | enemy x position relative to map center, normalized by max map x distance |
| 42 | enemy_0_rel_y | enemy_state | enemy y position relative to map center, normalized by max map y distance |
| 43 | enemy_1_health | enemy_state | enemy health fraction |
| 44 | enemy_1_rel_x | enemy_state | enemy x position relative to map center, normalized by max map x distance |
| 45 | enemy_1_rel_y | enemy_state | enemy y position relative to map center, normalized by max map y distance |
| 46 | enemy_2_health | enemy_state | enemy health fraction |
| 47 | enemy_2_rel_x | enemy_state | enemy x position relative to map center, normalized by max map x distance |
| 48 | enemy_2_rel_y | enemy_state | enemy y position relative to map center, normalized by max map y distance |
| 49 | enemy_3_health | enemy_state | enemy health fraction |
| 50 | enemy_3_rel_x | enemy_state | enemy x position relative to map center, normalized by max map x distance |
| 51 | enemy_3_rel_y | enemy_state | enemy y position relative to map center, normalized by max map y distance |
| 52 | enemy_4_health | enemy_state | enemy health fraction |
| 53 | enemy_4_rel_x | enemy_state | enemy x position relative to map center, normalized by max map x distance |
| 54 | enemy_4_rel_y | enemy_state | enemy y position relative to map center, normalized by max map y distance |
| 55 | enemy_5_health | enemy_state | enemy health fraction |
| 56 | enemy_5_rel_x | enemy_state | enemy x position relative to map center, normalized by max map x distance |
| 57 | enemy_5_rel_y | enemy_state | enemy y position relative to map center, normalized by max map y distance |
| 58 | enemy_6_health | enemy_state | enemy health fraction |
| 59 | enemy_6_rel_x | enemy_state | enemy x position relative to map center, normalized by max map x distance |
| 60 | enemy_6_rel_y | enemy_state | enemy y position relative to map center, normalized by max map y distance |
| 61 | enemy_7_health | enemy_state | enemy health fraction |
| 62 | enemy_7_rel_x | enemy_state | enemy x position relative to map center, normalized by max map x distance |
| 63 | enemy_7_rel_y | enemy_state | enemy y position relative to map center, normalized by max map y distance |
| 64 | enemy_8_health | enemy_state | enemy health fraction |
| 65 | enemy_8_rel_x | enemy_state | enemy x position relative to map center, normalized by max map x distance |
| 66 | enemy_8_rel_y | enemy_state | enemy y position relative to map center, normalized by max map y distance |
| 67 | enemy_9_health | enemy_state | enemy health fraction |
| 68 | enemy_9_rel_x | enemy_state | enemy x position relative to map center, normalized by max map x distance |
| 69 | enemy_9_rel_y | enemy_state | enemy y position relative to map center, normalized by max map y distance |
| 70 | ally_0_last_action_0 | last_action_state | one-hot previous action of ally 0: action 0 |
| 71 | ally_0_last_action_1 | last_action_state | one-hot previous action of ally 0: action 1 |
| 72 | ally_0_last_action_2 | last_action_state | one-hot previous action of ally 0: action 2 |
| 73 | ally_0_last_action_3 | last_action_state | one-hot previous action of ally 0: action 3 |
| 74 | ally_0_last_action_4 | last_action_state | one-hot previous action of ally 0: action 4 |
| 75 | ally_0_last_action_5 | last_action_state | one-hot previous action of ally 0: action 5 |
| 76 | ally_0_last_action_6 | last_action_state | one-hot previous action of ally 0: action 6 |
| 77 | ally_0_last_action_7 | last_action_state | one-hot previous action of ally 0: action 7 |
| 78 | ally_0_last_action_8 | last_action_state | one-hot previous action of ally 0: action 8 |
| 79 | ally_0_last_action_9 | last_action_state | one-hot previous action of ally 0: action 9 |
| 80 | ally_0_last_action_10 | last_action_state | one-hot previous action of ally 0: action 10 |
| 81 | ally_0_last_action_11 | last_action_state | one-hot previous action of ally 0: action 11 |
| 82 | ally_0_last_action_12 | last_action_state | one-hot previous action of ally 0: action 12 |
| 83 | ally_0_last_action_13 | last_action_state | one-hot previous action of ally 0: action 13 |
| 84 | ally_0_last_action_14 | last_action_state | one-hot previous action of ally 0: action 14 |
| 85 | ally_0_last_action_15 | last_action_state | one-hot previous action of ally 0: action 15 |
| 86 | ally_1_last_action_0 | last_action_state | one-hot previous action of ally 1: action 0 |
| 87 | ally_1_last_action_1 | last_action_state | one-hot previous action of ally 1: action 1 |
| 88 | ally_1_last_action_2 | last_action_state | one-hot previous action of ally 1: action 2 |
| 89 | ally_1_last_action_3 | last_action_state | one-hot previous action of ally 1: action 3 |
| 90 | ally_1_last_action_4 | last_action_state | one-hot previous action of ally 1: action 4 |
| 91 | ally_1_last_action_5 | last_action_state | one-hot previous action of ally 1: action 5 |
| 92 | ally_1_last_action_6 | last_action_state | one-hot previous action of ally 1: action 6 |
| 93 | ally_1_last_action_7 | last_action_state | one-hot previous action of ally 1: action 7 |
| 94 | ally_1_last_action_8 | last_action_state | one-hot previous action of ally 1: action 8 |
| 95 | ally_1_last_action_9 | last_action_state | one-hot previous action of ally 1: action 9 |
| 96 | ally_1_last_action_10 | last_action_state | one-hot previous action of ally 1: action 10 |
| 97 | ally_1_last_action_11 | last_action_state | one-hot previous action of ally 1: action 11 |
| 98 | ally_1_last_action_12 | last_action_state | one-hot previous action of ally 1: action 12 |
| 99 | ally_1_last_action_13 | last_action_state | one-hot previous action of ally 1: action 13 |
| 100 | ally_1_last_action_14 | last_action_state | one-hot previous action of ally 1: action 14 |
| 101 | ally_1_last_action_15 | last_action_state | one-hot previous action of ally 1: action 15 |
| 102 | ally_2_last_action_0 | last_action_state | one-hot previous action of ally 2: action 0 |
| 103 | ally_2_last_action_1 | last_action_state | one-hot previous action of ally 2: action 1 |
| 104 | ally_2_last_action_2 | last_action_state | one-hot previous action of ally 2: action 2 |
| 105 | ally_2_last_action_3 | last_action_state | one-hot previous action of ally 2: action 3 |
| 106 | ally_2_last_action_4 | last_action_state | one-hot previous action of ally 2: action 4 |
| 107 | ally_2_last_action_5 | last_action_state | one-hot previous action of ally 2: action 5 |
| 108 | ally_2_last_action_6 | last_action_state | one-hot previous action of ally 2: action 6 |
| 109 | ally_2_last_action_7 | last_action_state | one-hot previous action of ally 2: action 7 |
| 110 | ally_2_last_action_8 | last_action_state | one-hot previous action of ally 2: action 8 |
| 111 | ally_2_last_action_9 | last_action_state | one-hot previous action of ally 2: action 9 |
| 112 | ally_2_last_action_10 | last_action_state | one-hot previous action of ally 2: action 10 |
| 113 | ally_2_last_action_11 | last_action_state | one-hot previous action of ally 2: action 11 |
| 114 | ally_2_last_action_12 | last_action_state | one-hot previous action of ally 2: action 12 |
| 115 | ally_2_last_action_13 | last_action_state | one-hot previous action of ally 2: action 13 |
| 116 | ally_2_last_action_14 | last_action_state | one-hot previous action of ally 2: action 14 |
| 117 | ally_2_last_action_15 | last_action_state | one-hot previous action of ally 2: action 15 |
| 118 | ally_3_last_action_0 | last_action_state | one-hot previous action of ally 3: action 0 |
| 119 | ally_3_last_action_1 | last_action_state | one-hot previous action of ally 3: action 1 |
| 120 | ally_3_last_action_2 | last_action_state | one-hot previous action of ally 3: action 2 |
| 121 | ally_3_last_action_3 | last_action_state | one-hot previous action of ally 3: action 3 |
| 122 | ally_3_last_action_4 | last_action_state | one-hot previous action of ally 3: action 4 |
| 123 | ally_3_last_action_5 | last_action_state | one-hot previous action of ally 3: action 5 |
| 124 | ally_3_last_action_6 | last_action_state | one-hot previous action of ally 3: action 6 |
| 125 | ally_3_last_action_7 | last_action_state | one-hot previous action of ally 3: action 7 |
| 126 | ally_3_last_action_8 | last_action_state | one-hot previous action of ally 3: action 8 |
| 127 | ally_3_last_action_9 | last_action_state | one-hot previous action of ally 3: action 9 |
| 128 | ally_3_last_action_10 | last_action_state | one-hot previous action of ally 3: action 10 |
| 129 | ally_3_last_action_11 | last_action_state | one-hot previous action of ally 3: action 11 |
| 130 | ally_3_last_action_12 | last_action_state | one-hot previous action of ally 3: action 12 |
| 131 | ally_3_last_action_13 | last_action_state | one-hot previous action of ally 3: action 13 |
| 132 | ally_3_last_action_14 | last_action_state | one-hot previous action of ally 3: action 14 |
| 133 | ally_3_last_action_15 | last_action_state | one-hot previous action of ally 3: action 15 |
| 134 | ally_4_last_action_0 | last_action_state | one-hot previous action of ally 4: action 0 |
| 135 | ally_4_last_action_1 | last_action_state | one-hot previous action of ally 4: action 1 |
| 136 | ally_4_last_action_2 | last_action_state | one-hot previous action of ally 4: action 2 |
| 137 | ally_4_last_action_3 | last_action_state | one-hot previous action of ally 4: action 3 |
| 138 | ally_4_last_action_4 | last_action_state | one-hot previous action of ally 4: action 4 |
| 139 | ally_4_last_action_5 | last_action_state | one-hot previous action of ally 4: action 5 |
| 140 | ally_4_last_action_6 | last_action_state | one-hot previous action of ally 4: action 6 |
| 141 | ally_4_last_action_7 | last_action_state | one-hot previous action of ally 4: action 7 |
| 142 | ally_4_last_action_8 | last_action_state | one-hot previous action of ally 4: action 8 |
| 143 | ally_4_last_action_9 | last_action_state | one-hot previous action of ally 4: action 9 |
| 144 | ally_4_last_action_10 | last_action_state | one-hot previous action of ally 4: action 10 |
| 145 | ally_4_last_action_11 | last_action_state | one-hot previous action of ally 4: action 11 |
| 146 | ally_4_last_action_12 | last_action_state | one-hot previous action of ally 4: action 12 |
| 147 | ally_4_last_action_13 | last_action_state | one-hot previous action of ally 4: action 13 |
| 148 | ally_4_last_action_14 | last_action_state | one-hot previous action of ally 4: action 14 |
| 149 | ally_4_last_action_15 | last_action_state | one-hot previous action of ally 4: action 15 |
| 150 | ally_5_last_action_0 | last_action_state | one-hot previous action of ally 5: action 0 |
| 151 | ally_5_last_action_1 | last_action_state | one-hot previous action of ally 5: action 1 |
| 152 | ally_5_last_action_2 | last_action_state | one-hot previous action of ally 5: action 2 |
| 153 | ally_5_last_action_3 | last_action_state | one-hot previous action of ally 5: action 3 |
| 154 | ally_5_last_action_4 | last_action_state | one-hot previous action of ally 5: action 4 |
| 155 | ally_5_last_action_5 | last_action_state | one-hot previous action of ally 5: action 5 |
| 156 | ally_5_last_action_6 | last_action_state | one-hot previous action of ally 5: action 6 |
| 157 | ally_5_last_action_7 | last_action_state | one-hot previous action of ally 5: action 7 |
| 158 | ally_5_last_action_8 | last_action_state | one-hot previous action of ally 5: action 8 |
| 159 | ally_5_last_action_9 | last_action_state | one-hot previous action of ally 5: action 9 |
| 160 | ally_5_last_action_10 | last_action_state | one-hot previous action of ally 5: action 10 |
| 161 | ally_5_last_action_11 | last_action_state | one-hot previous action of ally 5: action 11 |
| 162 | ally_5_last_action_12 | last_action_state | one-hot previous action of ally 5: action 12 |
| 163 | ally_5_last_action_13 | last_action_state | one-hot previous action of ally 5: action 13 |
| 164 | ally_5_last_action_14 | last_action_state | one-hot previous action of ally 5: action 14 |
| 165 | ally_5_last_action_15 | last_action_state | one-hot previous action of ally 5: action 15 |
| 166 | ally_6_last_action_0 | last_action_state | one-hot previous action of ally 6: action 0 |
| 167 | ally_6_last_action_1 | last_action_state | one-hot previous action of ally 6: action 1 |
| 168 | ally_6_last_action_2 | last_action_state | one-hot previous action of ally 6: action 2 |
| 169 | ally_6_last_action_3 | last_action_state | one-hot previous action of ally 6: action 3 |
| 170 | ally_6_last_action_4 | last_action_state | one-hot previous action of ally 6: action 4 |
| 171 | ally_6_last_action_5 | last_action_state | one-hot previous action of ally 6: action 5 |
| 172 | ally_6_last_action_6 | last_action_state | one-hot previous action of ally 6: action 6 |
| 173 | ally_6_last_action_7 | last_action_state | one-hot previous action of ally 6: action 7 |
| 174 | ally_6_last_action_8 | last_action_state | one-hot previous action of ally 6: action 8 |
| 175 | ally_6_last_action_9 | last_action_state | one-hot previous action of ally 6: action 9 |
| 176 | ally_6_last_action_10 | last_action_state | one-hot previous action of ally 6: action 10 |
| 177 | ally_6_last_action_11 | last_action_state | one-hot previous action of ally 6: action 11 |
| 178 | ally_6_last_action_12 | last_action_state | one-hot previous action of ally 6: action 12 |
| 179 | ally_6_last_action_13 | last_action_state | one-hot previous action of ally 6: action 13 |
| 180 | ally_6_last_action_14 | last_action_state | one-hot previous action of ally 6: action 14 |
| 181 | ally_6_last_action_15 | last_action_state | one-hot previous action of ally 6: action 15 |
| 182 | ally_7_last_action_0 | last_action_state | one-hot previous action of ally 7: action 0 |
| 183 | ally_7_last_action_1 | last_action_state | one-hot previous action of ally 7: action 1 |
| 184 | ally_7_last_action_2 | last_action_state | one-hot previous action of ally 7: action 2 |
| 185 | ally_7_last_action_3 | last_action_state | one-hot previous action of ally 7: action 3 |
| 186 | ally_7_last_action_4 | last_action_state | one-hot previous action of ally 7: action 4 |
| 187 | ally_7_last_action_5 | last_action_state | one-hot previous action of ally 7: action 5 |
| 188 | ally_7_last_action_6 | last_action_state | one-hot previous action of ally 7: action 6 |
| 189 | ally_7_last_action_7 | last_action_state | one-hot previous action of ally 7: action 7 |
| 190 | ally_7_last_action_8 | last_action_state | one-hot previous action of ally 7: action 8 |
| 191 | ally_7_last_action_9 | last_action_state | one-hot previous action of ally 7: action 9 |
| 192 | ally_7_last_action_10 | last_action_state | one-hot previous action of ally 7: action 10 |
| 193 | ally_7_last_action_11 | last_action_state | one-hot previous action of ally 7: action 11 |
| 194 | ally_7_last_action_12 | last_action_state | one-hot previous action of ally 7: action 12 |
| 195 | ally_7_last_action_13 | last_action_state | one-hot previous action of ally 7: action 13 |
| 196 | ally_7_last_action_14 | last_action_state | one-hot previous action of ally 7: action 14 |
| 197 | ally_7_last_action_15 | last_action_state | one-hot previous action of ally 7: action 15 |
| 198 | ally_8_last_action_0 | last_action_state | one-hot previous action of ally 8: action 0 |
| 199 | ally_8_last_action_1 | last_action_state | one-hot previous action of ally 8: action 1 |
| 200 | ally_8_last_action_2 | last_action_state | one-hot previous action of ally 8: action 2 |
| 201 | ally_8_last_action_3 | last_action_state | one-hot previous action of ally 8: action 3 |
| 202 | ally_8_last_action_4 | last_action_state | one-hot previous action of ally 8: action 4 |
| 203 | ally_8_last_action_5 | last_action_state | one-hot previous action of ally 8: action 5 |
| 204 | ally_8_last_action_6 | last_action_state | one-hot previous action of ally 8: action 6 |
| 205 | ally_8_last_action_7 | last_action_state | one-hot previous action of ally 8: action 7 |
| 206 | ally_8_last_action_8 | last_action_state | one-hot previous action of ally 8: action 8 |
| 207 | ally_8_last_action_9 | last_action_state | one-hot previous action of ally 8: action 9 |
| 208 | ally_8_last_action_10 | last_action_state | one-hot previous action of ally 8: action 10 |
| 209 | ally_8_last_action_11 | last_action_state | one-hot previous action of ally 8: action 11 |
| 210 | ally_8_last_action_12 | last_action_state | one-hot previous action of ally 8: action 12 |
| 211 | ally_8_last_action_13 | last_action_state | one-hot previous action of ally 8: action 13 |
| 212 | ally_8_last_action_14 | last_action_state | one-hot previous action of ally 8: action 14 |
| 213 | ally_8_last_action_15 | last_action_state | one-hot previous action of ally 8: action 15 |
| 214 | ally_9_last_action_0 | last_action_state | one-hot previous action of ally 9: action 0 |
| 215 | ally_9_last_action_1 | last_action_state | one-hot previous action of ally 9: action 1 |
| 216 | ally_9_last_action_2 | last_action_state | one-hot previous action of ally 9: action 2 |
| 217 | ally_9_last_action_3 | last_action_state | one-hot previous action of ally 9: action 3 |
| 218 | ally_9_last_action_4 | last_action_state | one-hot previous action of ally 9: action 4 |
| 219 | ally_9_last_action_5 | last_action_state | one-hot previous action of ally 9: action 5 |
| 220 | ally_9_last_action_6 | last_action_state | one-hot previous action of ally 9: action 6 |
| 221 | ally_9_last_action_7 | last_action_state | one-hot previous action of ally 9: action 7 |
| 222 | ally_9_last_action_8 | last_action_state | one-hot previous action of ally 9: action 8 |
| 223 | ally_9_last_action_9 | last_action_state | one-hot previous action of ally 9: action 9 |
| 224 | ally_9_last_action_10 | last_action_state | one-hot previous action of ally 9: action 10 |
| 225 | ally_9_last_action_11 | last_action_state | one-hot previous action of ally 9: action 11 |
| 226 | ally_9_last_action_12 | last_action_state | one-hot previous action of ally 9: action 12 |
| 227 | ally_9_last_action_13 | last_action_state | one-hot previous action of ally 9: action 13 |
| 228 | ally_9_last_action_14 | last_action_state | one-hot previous action of ally 9: action 14 |
| 229 | ally_9_last_action_15 | last_action_state | one-hot previous action of ally 9: action 15 |

## 2s3z

2 allied Stalkers and 3 allied Zealots vs 2 enemy Stalkers and 3 enemy Zealots

Shape source: `2s3z/expert/qmix_2022-04-02_14-48-43/part_0.h5`

### Action Dimensions

| action_id | name | meaning |
| --- | --- | --- |
| 0 | no-op | no-op; usually only available for dead units |
| 1 | stop | stop |
| 2 | move_north | move_north |
| 3 | move_south | move_south |
| 4 | move_east | move_east |
| 5 | move_west | move_west |
| 6 | attack_enemy_0 | attack enemy unit 0 |
| 7 | attack_enemy_1 | attack enemy unit 1 |
| 8 | attack_enemy_2 | attack enemy unit 2 |
| 9 | attack_enemy_3 | attack enemy unit 3 |
| 10 | attack_enemy_4 | attack enemy unit 4 |

### Observation Ranges

| component | range | dim | per_entity_dim |
| --- | --- | --- | --- |
| move_feats | [0, 4] | 4 |  |
| enemy_feats | [4, 44] | 40 | 8 |
| ally_feats | [44, 76] | 32 | 8 |
| own_feats | [76, 80] | 4 |  |

Observation feature names by index:

| index | name | group | meaning |
| --- | --- | --- | --- |
| 0 | move_north | move_feats | whether this movement direction is currently available for this observing agent |
| 1 | move_south | move_feats | whether this movement direction is currently available for this observing agent |
| 2 | move_east | move_feats | whether this movement direction is currently available for this observing agent |
| 3 | move_west | move_feats | whether this movement direction is currently available for this observing agent |
| 4 | enemy_0_available | enemy_feats | whether the corresponding attack action is currently available for this agent, i.e. the enemy is alive and in shooting range |
| 5 | enemy_0_distance | enemy_feats | normalized distance from this agent to the enemy |
| 6 | enemy_0_rel_x | enemy_feats | enemy x position relative to this agent, normalized by sight range |
| 7 | enemy_0_rel_y | enemy_feats | enemy y position relative to this agent, normalized by sight range |
| 8 | enemy_0_health | enemy_feats | enemy health fraction |
| 9 | enemy_0_shield | enemy_feats | enemy shield fraction |
| 10 | enemy_0_type_0 | enemy_feats | enemy Zealot unit-type bit |
| 11 | enemy_0_type_1 | enemy_feats | enemy Stalker unit-type bit |
| 12 | enemy_1_available | enemy_feats | whether the corresponding attack action is currently available for this agent, i.e. the enemy is alive and in shooting range |
| 13 | enemy_1_distance | enemy_feats | normalized distance from this agent to the enemy |
| 14 | enemy_1_rel_x | enemy_feats | enemy x position relative to this agent, normalized by sight range |
| 15 | enemy_1_rel_y | enemy_feats | enemy y position relative to this agent, normalized by sight range |
| 16 | enemy_1_health | enemy_feats | enemy health fraction |
| 17 | enemy_1_shield | enemy_feats | enemy shield fraction |
| 18 | enemy_1_type_0 | enemy_feats | enemy Zealot unit-type bit |
| 19 | enemy_1_type_1 | enemy_feats | enemy Stalker unit-type bit |
| 20 | enemy_2_available | enemy_feats | whether the corresponding attack action is currently available for this agent, i.e. the enemy is alive and in shooting range |
| 21 | enemy_2_distance | enemy_feats | normalized distance from this agent to the enemy |
| 22 | enemy_2_rel_x | enemy_feats | enemy x position relative to this agent, normalized by sight range |
| 23 | enemy_2_rel_y | enemy_feats | enemy y position relative to this agent, normalized by sight range |
| 24 | enemy_2_health | enemy_feats | enemy health fraction |
| 25 | enemy_2_shield | enemy_feats | enemy shield fraction |
| 26 | enemy_2_type_0 | enemy_feats | enemy Zealot unit-type bit |
| 27 | enemy_2_type_1 | enemy_feats | enemy Stalker unit-type bit |
| 28 | enemy_3_available | enemy_feats | whether the corresponding attack action is currently available for this agent, i.e. the enemy is alive and in shooting range |
| 29 | enemy_3_distance | enemy_feats | normalized distance from this agent to the enemy |
| 30 | enemy_3_rel_x | enemy_feats | enemy x position relative to this agent, normalized by sight range |
| 31 | enemy_3_rel_y | enemy_feats | enemy y position relative to this agent, normalized by sight range |
| 32 | enemy_3_health | enemy_feats | enemy health fraction |
| 33 | enemy_3_shield | enemy_feats | enemy shield fraction |
| 34 | enemy_3_type_0 | enemy_feats | enemy Zealot unit-type bit |
| 35 | enemy_3_type_1 | enemy_feats | enemy Stalker unit-type bit |
| 36 | enemy_4_available | enemy_feats | whether the corresponding attack action is currently available for this agent, i.e. the enemy is alive and in shooting range |
| 37 | enemy_4_distance | enemy_feats | normalized distance from this agent to the enemy |
| 38 | enemy_4_rel_x | enemy_feats | enemy x position relative to this agent, normalized by sight range |
| 39 | enemy_4_rel_y | enemy_feats | enemy y position relative to this agent, normalized by sight range |
| 40 | enemy_4_health | enemy_feats | enemy health fraction |
| 41 | enemy_4_shield | enemy_feats | enemy shield fraction |
| 42 | enemy_4_type_0 | enemy_feats | enemy Zealot unit-type bit |
| 43 | enemy_4_type_1 | enemy_feats | enemy Stalker unit-type bit |
| 44 | ally_slot_0_visible | ally_feats | whether this other allied unit is visible to the observing agent |
| 45 | ally_slot_0_distance | ally_feats | normalized distance from this agent to the ally |
| 46 | ally_slot_0_rel_x | ally_feats | ally x position relative to this agent, normalized by sight range |
| 47 | ally_slot_0_rel_y | ally_feats | ally y position relative to this agent, normalized by sight range |
| 48 | ally_slot_0_health | ally_feats | ally health fraction |
| 49 | ally_slot_0_shield | ally_feats | ally shield fraction |
| 50 | ally_slot_0_type_0 | ally_feats | ally Zealot unit-type bit |
| 51 | ally_slot_0_type_1 | ally_feats | ally Stalker unit-type bit |
| 52 | ally_slot_1_visible | ally_feats | whether this other allied unit is visible to the observing agent |
| 53 | ally_slot_1_distance | ally_feats | normalized distance from this agent to the ally |
| 54 | ally_slot_1_rel_x | ally_feats | ally x position relative to this agent, normalized by sight range |
| 55 | ally_slot_1_rel_y | ally_feats | ally y position relative to this agent, normalized by sight range |
| 56 | ally_slot_1_health | ally_feats | ally health fraction |
| 57 | ally_slot_1_shield | ally_feats | ally shield fraction |
| 58 | ally_slot_1_type_0 | ally_feats | ally Zealot unit-type bit |
| 59 | ally_slot_1_type_1 | ally_feats | ally Stalker unit-type bit |
| 60 | ally_slot_2_visible | ally_feats | whether this other allied unit is visible to the observing agent |
| 61 | ally_slot_2_distance | ally_feats | normalized distance from this agent to the ally |
| 62 | ally_slot_2_rel_x | ally_feats | ally x position relative to this agent, normalized by sight range |
| 63 | ally_slot_2_rel_y | ally_feats | ally y position relative to this agent, normalized by sight range |
| 64 | ally_slot_2_health | ally_feats | ally health fraction |
| 65 | ally_slot_2_shield | ally_feats | ally shield fraction |
| 66 | ally_slot_2_type_0 | ally_feats | ally Zealot unit-type bit |
| 67 | ally_slot_2_type_1 | ally_feats | ally Stalker unit-type bit |
| 68 | ally_slot_3_visible | ally_feats | whether this other allied unit is visible to the observing agent |
| 69 | ally_slot_3_distance | ally_feats | normalized distance from this agent to the ally |
| 70 | ally_slot_3_rel_x | ally_feats | ally x position relative to this agent, normalized by sight range |
| 71 | ally_slot_3_rel_y | ally_feats | ally y position relative to this agent, normalized by sight range |
| 72 | ally_slot_3_health | ally_feats | ally health fraction |
| 73 | ally_slot_3_shield | ally_feats | ally shield fraction |
| 74 | ally_slot_3_type_0 | ally_feats | ally Zealot unit-type bit |
| 75 | ally_slot_3_type_1 | ally_feats | ally Stalker unit-type bit |
| 76 | own_health | own_feats | this agent's health fraction |
| 77 | own_shield | own_feats | this agent's shield fraction |
| 78 | own_type_0 | own_feats | this agent's Zealot unit-type bit |
| 79 | own_type_1 | own_feats | this agent's Stalker unit-type bit |

### State Ranges

| component | range | dim | per_entity_dim |
| --- | --- | --- | --- |
| ally_state | [0, 35] | 35 | 7 |
| enemy_state | [35, 65] | 30 | 6 |
| last_action_state | [65, 120] | 55 | 11 |

State feature names by index:

| index | name | group | meaning |
| --- | --- | --- | --- |
| 0 | ally_0_health | ally_state | ally health fraction |
| 1 | ally_0_weapon_cooldown | ally_state | ally weapon cooldown / energy-like combat feature |
| 2 | ally_0_rel_x | ally_state | ally x position relative to map center, normalized by max map x distance |
| 3 | ally_0_rel_y | ally_state | ally y position relative to map center, normalized by max map y distance |
| 4 | ally_0_shield | ally_state | ally shield fraction |
| 5 | ally_0_type_0 | ally_state | ally Zealot unit-type bit |
| 6 | ally_0_type_1 | ally_state | ally Stalker unit-type bit |
| 7 | ally_1_health | ally_state | ally health fraction |
| 8 | ally_1_weapon_cooldown | ally_state | ally weapon cooldown / energy-like combat feature |
| 9 | ally_1_rel_x | ally_state | ally x position relative to map center, normalized by max map x distance |
| 10 | ally_1_rel_y | ally_state | ally y position relative to map center, normalized by max map y distance |
| 11 | ally_1_shield | ally_state | ally shield fraction |
| 12 | ally_1_type_0 | ally_state | ally Zealot unit-type bit |
| 13 | ally_1_type_1 | ally_state | ally Stalker unit-type bit |
| 14 | ally_2_health | ally_state | ally health fraction |
| 15 | ally_2_weapon_cooldown | ally_state | ally weapon cooldown / energy-like combat feature |
| 16 | ally_2_rel_x | ally_state | ally x position relative to map center, normalized by max map x distance |
| 17 | ally_2_rel_y | ally_state | ally y position relative to map center, normalized by max map y distance |
| 18 | ally_2_shield | ally_state | ally shield fraction |
| 19 | ally_2_type_0 | ally_state | ally Zealot unit-type bit |
| 20 | ally_2_type_1 | ally_state | ally Stalker unit-type bit |
| 21 | ally_3_health | ally_state | ally health fraction |
| 22 | ally_3_weapon_cooldown | ally_state | ally weapon cooldown / energy-like combat feature |
| 23 | ally_3_rel_x | ally_state | ally x position relative to map center, normalized by max map x distance |
| 24 | ally_3_rel_y | ally_state | ally y position relative to map center, normalized by max map y distance |
| 25 | ally_3_shield | ally_state | ally shield fraction |
| 26 | ally_3_type_0 | ally_state | ally Zealot unit-type bit |
| 27 | ally_3_type_1 | ally_state | ally Stalker unit-type bit |
| 28 | ally_4_health | ally_state | ally health fraction |
| 29 | ally_4_weapon_cooldown | ally_state | ally weapon cooldown / energy-like combat feature |
| 30 | ally_4_rel_x | ally_state | ally x position relative to map center, normalized by max map x distance |
| 31 | ally_4_rel_y | ally_state | ally y position relative to map center, normalized by max map y distance |
| 32 | ally_4_shield | ally_state | ally shield fraction |
| 33 | ally_4_type_0 | ally_state | ally Zealot unit-type bit |
| 34 | ally_4_type_1 | ally_state | ally Stalker unit-type bit |
| 35 | enemy_0_health | enemy_state | enemy health fraction |
| 36 | enemy_0_rel_x | enemy_state | enemy x position relative to map center, normalized by max map x distance |
| 37 | enemy_0_rel_y | enemy_state | enemy y position relative to map center, normalized by max map y distance |
| 38 | enemy_0_shield | enemy_state | enemy shield fraction |
| 39 | enemy_0_type_0 | enemy_state | enemy Zealot unit-type bit |
| 40 | enemy_0_type_1 | enemy_state | enemy Stalker unit-type bit |
| 41 | enemy_1_health | enemy_state | enemy health fraction |
| 42 | enemy_1_rel_x | enemy_state | enemy x position relative to map center, normalized by max map x distance |
| 43 | enemy_1_rel_y | enemy_state | enemy y position relative to map center, normalized by max map y distance |
| 44 | enemy_1_shield | enemy_state | enemy shield fraction |
| 45 | enemy_1_type_0 | enemy_state | enemy Zealot unit-type bit |
| 46 | enemy_1_type_1 | enemy_state | enemy Stalker unit-type bit |
| 47 | enemy_2_health | enemy_state | enemy health fraction |
| 48 | enemy_2_rel_x | enemy_state | enemy x position relative to map center, normalized by max map x distance |
| 49 | enemy_2_rel_y | enemy_state | enemy y position relative to map center, normalized by max map y distance |
| 50 | enemy_2_shield | enemy_state | enemy shield fraction |
| 51 | enemy_2_type_0 | enemy_state | enemy Zealot unit-type bit |
| 52 | enemy_2_type_1 | enemy_state | enemy Stalker unit-type bit |
| 53 | enemy_3_health | enemy_state | enemy health fraction |
| 54 | enemy_3_rel_x | enemy_state | enemy x position relative to map center, normalized by max map x distance |
| 55 | enemy_3_rel_y | enemy_state | enemy y position relative to map center, normalized by max map y distance |
| 56 | enemy_3_shield | enemy_state | enemy shield fraction |
| 57 | enemy_3_type_0 | enemy_state | enemy Zealot unit-type bit |
| 58 | enemy_3_type_1 | enemy_state | enemy Stalker unit-type bit |
| 59 | enemy_4_health | enemy_state | enemy health fraction |
| 60 | enemy_4_rel_x | enemy_state | enemy x position relative to map center, normalized by max map x distance |
| 61 | enemy_4_rel_y | enemy_state | enemy y position relative to map center, normalized by max map y distance |
| 62 | enemy_4_shield | enemy_state | enemy shield fraction |
| 63 | enemy_4_type_0 | enemy_state | enemy Zealot unit-type bit |
| 64 | enemy_4_type_1 | enemy_state | enemy Stalker unit-type bit |
| 65 | ally_0_last_action_0 | last_action_state | one-hot previous action of ally 0: action 0 |
| 66 | ally_0_last_action_1 | last_action_state | one-hot previous action of ally 0: action 1 |
| 67 | ally_0_last_action_2 | last_action_state | one-hot previous action of ally 0: action 2 |
| 68 | ally_0_last_action_3 | last_action_state | one-hot previous action of ally 0: action 3 |
| 69 | ally_0_last_action_4 | last_action_state | one-hot previous action of ally 0: action 4 |
| 70 | ally_0_last_action_5 | last_action_state | one-hot previous action of ally 0: action 5 |
| 71 | ally_0_last_action_6 | last_action_state | one-hot previous action of ally 0: action 6 |
| 72 | ally_0_last_action_7 | last_action_state | one-hot previous action of ally 0: action 7 |
| 73 | ally_0_last_action_8 | last_action_state | one-hot previous action of ally 0: action 8 |
| 74 | ally_0_last_action_9 | last_action_state | one-hot previous action of ally 0: action 9 |
| 75 | ally_0_last_action_10 | last_action_state | one-hot previous action of ally 0: action 10 |
| 76 | ally_1_last_action_0 | last_action_state | one-hot previous action of ally 1: action 0 |
| 77 | ally_1_last_action_1 | last_action_state | one-hot previous action of ally 1: action 1 |
| 78 | ally_1_last_action_2 | last_action_state | one-hot previous action of ally 1: action 2 |
| 79 | ally_1_last_action_3 | last_action_state | one-hot previous action of ally 1: action 3 |
| 80 | ally_1_last_action_4 | last_action_state | one-hot previous action of ally 1: action 4 |
| 81 | ally_1_last_action_5 | last_action_state | one-hot previous action of ally 1: action 5 |
| 82 | ally_1_last_action_6 | last_action_state | one-hot previous action of ally 1: action 6 |
| 83 | ally_1_last_action_7 | last_action_state | one-hot previous action of ally 1: action 7 |
| 84 | ally_1_last_action_8 | last_action_state | one-hot previous action of ally 1: action 8 |
| 85 | ally_1_last_action_9 | last_action_state | one-hot previous action of ally 1: action 9 |
| 86 | ally_1_last_action_10 | last_action_state | one-hot previous action of ally 1: action 10 |
| 87 | ally_2_last_action_0 | last_action_state | one-hot previous action of ally 2: action 0 |
| 88 | ally_2_last_action_1 | last_action_state | one-hot previous action of ally 2: action 1 |
| 89 | ally_2_last_action_2 | last_action_state | one-hot previous action of ally 2: action 2 |
| 90 | ally_2_last_action_3 | last_action_state | one-hot previous action of ally 2: action 3 |
| 91 | ally_2_last_action_4 | last_action_state | one-hot previous action of ally 2: action 4 |
| 92 | ally_2_last_action_5 | last_action_state | one-hot previous action of ally 2: action 5 |
| 93 | ally_2_last_action_6 | last_action_state | one-hot previous action of ally 2: action 6 |
| 94 | ally_2_last_action_7 | last_action_state | one-hot previous action of ally 2: action 7 |
| 95 | ally_2_last_action_8 | last_action_state | one-hot previous action of ally 2: action 8 |
| 96 | ally_2_last_action_9 | last_action_state | one-hot previous action of ally 2: action 9 |
| 97 | ally_2_last_action_10 | last_action_state | one-hot previous action of ally 2: action 10 |
| 98 | ally_3_last_action_0 | last_action_state | one-hot previous action of ally 3: action 0 |
| 99 | ally_3_last_action_1 | last_action_state | one-hot previous action of ally 3: action 1 |
| 100 | ally_3_last_action_2 | last_action_state | one-hot previous action of ally 3: action 2 |
| 101 | ally_3_last_action_3 | last_action_state | one-hot previous action of ally 3: action 3 |
| 102 | ally_3_last_action_4 | last_action_state | one-hot previous action of ally 3: action 4 |
| 103 | ally_3_last_action_5 | last_action_state | one-hot previous action of ally 3: action 5 |
| 104 | ally_3_last_action_6 | last_action_state | one-hot previous action of ally 3: action 6 |
| 105 | ally_3_last_action_7 | last_action_state | one-hot previous action of ally 3: action 7 |
| 106 | ally_3_last_action_8 | last_action_state | one-hot previous action of ally 3: action 8 |
| 107 | ally_3_last_action_9 | last_action_state | one-hot previous action of ally 3: action 9 |
| 108 | ally_3_last_action_10 | last_action_state | one-hot previous action of ally 3: action 10 |
| 109 | ally_4_last_action_0 | last_action_state | one-hot previous action of ally 4: action 0 |
| 110 | ally_4_last_action_1 | last_action_state | one-hot previous action of ally 4: action 1 |
| 111 | ally_4_last_action_2 | last_action_state | one-hot previous action of ally 4: action 2 |
| 112 | ally_4_last_action_3 | last_action_state | one-hot previous action of ally 4: action 3 |
| 113 | ally_4_last_action_4 | last_action_state | one-hot previous action of ally 4: action 4 |
| 114 | ally_4_last_action_5 | last_action_state | one-hot previous action of ally 4: action 5 |
| 115 | ally_4_last_action_6 | last_action_state | one-hot previous action of ally 4: action 6 |
| 116 | ally_4_last_action_7 | last_action_state | one-hot previous action of ally 4: action 7 |
| 117 | ally_4_last_action_8 | last_action_state | one-hot previous action of ally 4: action 8 |
| 118 | ally_4_last_action_9 | last_action_state | one-hot previous action of ally 4: action 9 |
| 119 | ally_4_last_action_10 | last_action_state | one-hot previous action of ally 4: action 10 |

## 2s4z

2 allied Stalkers and 4 allied Zealots vs 2 enemy Stalkers and 4 enemy Zealots

Shape source: `2s4z/expert/qmix_2022-04-21_01-49-45/part_0.h5`

### Action Dimensions

| action_id | name | meaning |
| --- | --- | --- |
| 0 | no-op | no-op; usually only available for dead units |
| 1 | stop | stop |
| 2 | move_north | move_north |
| 3 | move_south | move_south |
| 4 | move_east | move_east |
| 5 | move_west | move_west |
| 6 | attack_enemy_0 | attack enemy unit 0 |
| 7 | attack_enemy_1 | attack enemy unit 1 |
| 8 | attack_enemy_2 | attack enemy unit 2 |
| 9 | attack_enemy_3 | attack enemy unit 3 |
| 10 | attack_enemy_4 | attack enemy unit 4 |
| 11 | attack_enemy_5 | attack enemy unit 5 |

### Observation Ranges

| component | range | dim | per_entity_dim |
| --- | --- | --- | --- |
| move_feats | [0, 4] | 4 |  |
| enemy_feats | [4, 52] | 48 | 8 |
| ally_feats | [52, 92] | 40 | 8 |
| own_feats | [92, 96] | 4 |  |

Observation feature names by index:

| index | name | group | meaning |
| --- | --- | --- | --- |
| 0 | move_north | move_feats | whether this movement direction is currently available for this observing agent |
| 1 | move_south | move_feats | whether this movement direction is currently available for this observing agent |
| 2 | move_east | move_feats | whether this movement direction is currently available for this observing agent |
| 3 | move_west | move_feats | whether this movement direction is currently available for this observing agent |
| 4 | enemy_0_available | enemy_feats | whether the corresponding attack action is currently available for this agent, i.e. the enemy is alive and in shooting range |
| 5 | enemy_0_distance | enemy_feats | normalized distance from this agent to the enemy |
| 6 | enemy_0_rel_x | enemy_feats | enemy x position relative to this agent, normalized by sight range |
| 7 | enemy_0_rel_y | enemy_feats | enemy y position relative to this agent, normalized by sight range |
| 8 | enemy_0_health | enemy_feats | enemy health fraction |
| 9 | enemy_0_shield | enemy_feats | enemy shield fraction |
| 10 | enemy_0_type_0 | enemy_feats | enemy Zealot unit-type bit |
| 11 | enemy_0_type_1 | enemy_feats | enemy Stalker unit-type bit |
| 12 | enemy_1_available | enemy_feats | whether the corresponding attack action is currently available for this agent, i.e. the enemy is alive and in shooting range |
| 13 | enemy_1_distance | enemy_feats | normalized distance from this agent to the enemy |
| 14 | enemy_1_rel_x | enemy_feats | enemy x position relative to this agent, normalized by sight range |
| 15 | enemy_1_rel_y | enemy_feats | enemy y position relative to this agent, normalized by sight range |
| 16 | enemy_1_health | enemy_feats | enemy health fraction |
| 17 | enemy_1_shield | enemy_feats | enemy shield fraction |
| 18 | enemy_1_type_0 | enemy_feats | enemy Zealot unit-type bit |
| 19 | enemy_1_type_1 | enemy_feats | enemy Stalker unit-type bit |
| 20 | enemy_2_available | enemy_feats | whether the corresponding attack action is currently available for this agent, i.e. the enemy is alive and in shooting range |
| 21 | enemy_2_distance | enemy_feats | normalized distance from this agent to the enemy |
| 22 | enemy_2_rel_x | enemy_feats | enemy x position relative to this agent, normalized by sight range |
| 23 | enemy_2_rel_y | enemy_feats | enemy y position relative to this agent, normalized by sight range |
| 24 | enemy_2_health | enemy_feats | enemy health fraction |
| 25 | enemy_2_shield | enemy_feats | enemy shield fraction |
| 26 | enemy_2_type_0 | enemy_feats | enemy Zealot unit-type bit |
| 27 | enemy_2_type_1 | enemy_feats | enemy Stalker unit-type bit |
| 28 | enemy_3_available | enemy_feats | whether the corresponding attack action is currently available for this agent, i.e. the enemy is alive and in shooting range |
| 29 | enemy_3_distance | enemy_feats | normalized distance from this agent to the enemy |
| 30 | enemy_3_rel_x | enemy_feats | enemy x position relative to this agent, normalized by sight range |
| 31 | enemy_3_rel_y | enemy_feats | enemy y position relative to this agent, normalized by sight range |
| 32 | enemy_3_health | enemy_feats | enemy health fraction |
| 33 | enemy_3_shield | enemy_feats | enemy shield fraction |
| 34 | enemy_3_type_0 | enemy_feats | enemy Zealot unit-type bit |
| 35 | enemy_3_type_1 | enemy_feats | enemy Stalker unit-type bit |
| 36 | enemy_4_available | enemy_feats | whether the corresponding attack action is currently available for this agent, i.e. the enemy is alive and in shooting range |
| 37 | enemy_4_distance | enemy_feats | normalized distance from this agent to the enemy |
| 38 | enemy_4_rel_x | enemy_feats | enemy x position relative to this agent, normalized by sight range |
| 39 | enemy_4_rel_y | enemy_feats | enemy y position relative to this agent, normalized by sight range |
| 40 | enemy_4_health | enemy_feats | enemy health fraction |
| 41 | enemy_4_shield | enemy_feats | enemy shield fraction |
| 42 | enemy_4_type_0 | enemy_feats | enemy Zealot unit-type bit |
| 43 | enemy_4_type_1 | enemy_feats | enemy Stalker unit-type bit |
| 44 | enemy_5_available | enemy_feats | whether the corresponding attack action is currently available for this agent, i.e. the enemy is alive and in shooting range |
| 45 | enemy_5_distance | enemy_feats | normalized distance from this agent to the enemy |
| 46 | enemy_5_rel_x | enemy_feats | enemy x position relative to this agent, normalized by sight range |
| 47 | enemy_5_rel_y | enemy_feats | enemy y position relative to this agent, normalized by sight range |
| 48 | enemy_5_health | enemy_feats | enemy health fraction |
| 49 | enemy_5_shield | enemy_feats | enemy shield fraction |
| 50 | enemy_5_type_0 | enemy_feats | enemy Zealot unit-type bit |
| 51 | enemy_5_type_1 | enemy_feats | enemy Stalker unit-type bit |
| 52 | ally_slot_0_visible | ally_feats | whether this other allied unit is visible to the observing agent |
| 53 | ally_slot_0_distance | ally_feats | normalized distance from this agent to the ally |
| 54 | ally_slot_0_rel_x | ally_feats | ally x position relative to this agent, normalized by sight range |
| 55 | ally_slot_0_rel_y | ally_feats | ally y position relative to this agent, normalized by sight range |
| 56 | ally_slot_0_health | ally_feats | ally health fraction |
| 57 | ally_slot_0_shield | ally_feats | ally shield fraction |
| 58 | ally_slot_0_type_0 | ally_feats | ally Zealot unit-type bit |
| 59 | ally_slot_0_type_1 | ally_feats | ally Stalker unit-type bit |
| 60 | ally_slot_1_visible | ally_feats | whether this other allied unit is visible to the observing agent |
| 61 | ally_slot_1_distance | ally_feats | normalized distance from this agent to the ally |
| 62 | ally_slot_1_rel_x | ally_feats | ally x position relative to this agent, normalized by sight range |
| 63 | ally_slot_1_rel_y | ally_feats | ally y position relative to this agent, normalized by sight range |
| 64 | ally_slot_1_health | ally_feats | ally health fraction |
| 65 | ally_slot_1_shield | ally_feats | ally shield fraction |
| 66 | ally_slot_1_type_0 | ally_feats | ally Zealot unit-type bit |
| 67 | ally_slot_1_type_1 | ally_feats | ally Stalker unit-type bit |
| 68 | ally_slot_2_visible | ally_feats | whether this other allied unit is visible to the observing agent |
| 69 | ally_slot_2_distance | ally_feats | normalized distance from this agent to the ally |
| 70 | ally_slot_2_rel_x | ally_feats | ally x position relative to this agent, normalized by sight range |
| 71 | ally_slot_2_rel_y | ally_feats | ally y position relative to this agent, normalized by sight range |
| 72 | ally_slot_2_health | ally_feats | ally health fraction |
| 73 | ally_slot_2_shield | ally_feats | ally shield fraction |
| 74 | ally_slot_2_type_0 | ally_feats | ally Zealot unit-type bit |
| 75 | ally_slot_2_type_1 | ally_feats | ally Stalker unit-type bit |
| 76 | ally_slot_3_visible | ally_feats | whether this other allied unit is visible to the observing agent |
| 77 | ally_slot_3_distance | ally_feats | normalized distance from this agent to the ally |
| 78 | ally_slot_3_rel_x | ally_feats | ally x position relative to this agent, normalized by sight range |
| 79 | ally_slot_3_rel_y | ally_feats | ally y position relative to this agent, normalized by sight range |
| 80 | ally_slot_3_health | ally_feats | ally health fraction |
| 81 | ally_slot_3_shield | ally_feats | ally shield fraction |
| 82 | ally_slot_3_type_0 | ally_feats | ally Zealot unit-type bit |
| 83 | ally_slot_3_type_1 | ally_feats | ally Stalker unit-type bit |
| 84 | ally_slot_4_visible | ally_feats | whether this other allied unit is visible to the observing agent |
| 85 | ally_slot_4_distance | ally_feats | normalized distance from this agent to the ally |
| 86 | ally_slot_4_rel_x | ally_feats | ally x position relative to this agent, normalized by sight range |
| 87 | ally_slot_4_rel_y | ally_feats | ally y position relative to this agent, normalized by sight range |
| 88 | ally_slot_4_health | ally_feats | ally health fraction |
| 89 | ally_slot_4_shield | ally_feats | ally shield fraction |
| 90 | ally_slot_4_type_0 | ally_feats | ally Zealot unit-type bit |
| 91 | ally_slot_4_type_1 | ally_feats | ally Stalker unit-type bit |
| 92 | own_health | own_feats | this agent's health fraction |
| 93 | own_shield | own_feats | this agent's shield fraction |
| 94 | own_type_0 | own_feats | this agent's Zealot unit-type bit |
| 95 | own_type_1 | own_feats | this agent's Stalker unit-type bit |

### State Ranges

| component | range | dim | per_entity_dim |
| --- | --- | --- | --- |
| ally_state | [0, 42] | 42 | 7 |
| enemy_state | [42, 78] | 36 | 6 |
| last_action_state | [78, 150] | 72 | 12 |

State feature names by index:

| index | name | group | meaning |
| --- | --- | --- | --- |
| 0 | ally_0_health | ally_state | ally health fraction |
| 1 | ally_0_weapon_cooldown | ally_state | ally weapon cooldown / energy-like combat feature |
| 2 | ally_0_rel_x | ally_state | ally x position relative to map center, normalized by max map x distance |
| 3 | ally_0_rel_y | ally_state | ally y position relative to map center, normalized by max map y distance |
| 4 | ally_0_shield | ally_state | ally shield fraction |
| 5 | ally_0_type_0 | ally_state | ally Zealot unit-type bit |
| 6 | ally_0_type_1 | ally_state | ally Stalker unit-type bit |
| 7 | ally_1_health | ally_state | ally health fraction |
| 8 | ally_1_weapon_cooldown | ally_state | ally weapon cooldown / energy-like combat feature |
| 9 | ally_1_rel_x | ally_state | ally x position relative to map center, normalized by max map x distance |
| 10 | ally_1_rel_y | ally_state | ally y position relative to map center, normalized by max map y distance |
| 11 | ally_1_shield | ally_state | ally shield fraction |
| 12 | ally_1_type_0 | ally_state | ally Zealot unit-type bit |
| 13 | ally_1_type_1 | ally_state | ally Stalker unit-type bit |
| 14 | ally_2_health | ally_state | ally health fraction |
| 15 | ally_2_weapon_cooldown | ally_state | ally weapon cooldown / energy-like combat feature |
| 16 | ally_2_rel_x | ally_state | ally x position relative to map center, normalized by max map x distance |
| 17 | ally_2_rel_y | ally_state | ally y position relative to map center, normalized by max map y distance |
| 18 | ally_2_shield | ally_state | ally shield fraction |
| 19 | ally_2_type_0 | ally_state | ally Zealot unit-type bit |
| 20 | ally_2_type_1 | ally_state | ally Stalker unit-type bit |
| 21 | ally_3_health | ally_state | ally health fraction |
| 22 | ally_3_weapon_cooldown | ally_state | ally weapon cooldown / energy-like combat feature |
| 23 | ally_3_rel_x | ally_state | ally x position relative to map center, normalized by max map x distance |
| 24 | ally_3_rel_y | ally_state | ally y position relative to map center, normalized by max map y distance |
| 25 | ally_3_shield | ally_state | ally shield fraction |
| 26 | ally_3_type_0 | ally_state | ally Zealot unit-type bit |
| 27 | ally_3_type_1 | ally_state | ally Stalker unit-type bit |
| 28 | ally_4_health | ally_state | ally health fraction |
| 29 | ally_4_weapon_cooldown | ally_state | ally weapon cooldown / energy-like combat feature |
| 30 | ally_4_rel_x | ally_state | ally x position relative to map center, normalized by max map x distance |
| 31 | ally_4_rel_y | ally_state | ally y position relative to map center, normalized by max map y distance |
| 32 | ally_4_shield | ally_state | ally shield fraction |
| 33 | ally_4_type_0 | ally_state | ally Zealot unit-type bit |
| 34 | ally_4_type_1 | ally_state | ally Stalker unit-type bit |
| 35 | ally_5_health | ally_state | ally health fraction |
| 36 | ally_5_weapon_cooldown | ally_state | ally weapon cooldown / energy-like combat feature |
| 37 | ally_5_rel_x | ally_state | ally x position relative to map center, normalized by max map x distance |
| 38 | ally_5_rel_y | ally_state | ally y position relative to map center, normalized by max map y distance |
| 39 | ally_5_shield | ally_state | ally shield fraction |
| 40 | ally_5_type_0 | ally_state | ally Zealot unit-type bit |
| 41 | ally_5_type_1 | ally_state | ally Stalker unit-type bit |
| 42 | enemy_0_health | enemy_state | enemy health fraction |
| 43 | enemy_0_rel_x | enemy_state | enemy x position relative to map center, normalized by max map x distance |
| 44 | enemy_0_rel_y | enemy_state | enemy y position relative to map center, normalized by max map y distance |
| 45 | enemy_0_shield | enemy_state | enemy shield fraction |
| 46 | enemy_0_type_0 | enemy_state | enemy Zealot unit-type bit |
| 47 | enemy_0_type_1 | enemy_state | enemy Stalker unit-type bit |
| 48 | enemy_1_health | enemy_state | enemy health fraction |
| 49 | enemy_1_rel_x | enemy_state | enemy x position relative to map center, normalized by max map x distance |
| 50 | enemy_1_rel_y | enemy_state | enemy y position relative to map center, normalized by max map y distance |
| 51 | enemy_1_shield | enemy_state | enemy shield fraction |
| 52 | enemy_1_type_0 | enemy_state | enemy Zealot unit-type bit |
| 53 | enemy_1_type_1 | enemy_state | enemy Stalker unit-type bit |
| 54 | enemy_2_health | enemy_state | enemy health fraction |
| 55 | enemy_2_rel_x | enemy_state | enemy x position relative to map center, normalized by max map x distance |
| 56 | enemy_2_rel_y | enemy_state | enemy y position relative to map center, normalized by max map y distance |
| 57 | enemy_2_shield | enemy_state | enemy shield fraction |
| 58 | enemy_2_type_0 | enemy_state | enemy Zealot unit-type bit |
| 59 | enemy_2_type_1 | enemy_state | enemy Stalker unit-type bit |
| 60 | enemy_3_health | enemy_state | enemy health fraction |
| 61 | enemy_3_rel_x | enemy_state | enemy x position relative to map center, normalized by max map x distance |
| 62 | enemy_3_rel_y | enemy_state | enemy y position relative to map center, normalized by max map y distance |
| 63 | enemy_3_shield | enemy_state | enemy shield fraction |
| 64 | enemy_3_type_0 | enemy_state | enemy Zealot unit-type bit |
| 65 | enemy_3_type_1 | enemy_state | enemy Stalker unit-type bit |
| 66 | enemy_4_health | enemy_state | enemy health fraction |
| 67 | enemy_4_rel_x | enemy_state | enemy x position relative to map center, normalized by max map x distance |
| 68 | enemy_4_rel_y | enemy_state | enemy y position relative to map center, normalized by max map y distance |
| 69 | enemy_4_shield | enemy_state | enemy shield fraction |
| 70 | enemy_4_type_0 | enemy_state | enemy Zealot unit-type bit |
| 71 | enemy_4_type_1 | enemy_state | enemy Stalker unit-type bit |
| 72 | enemy_5_health | enemy_state | enemy health fraction |
| 73 | enemy_5_rel_x | enemy_state | enemy x position relative to map center, normalized by max map x distance |
| 74 | enemy_5_rel_y | enemy_state | enemy y position relative to map center, normalized by max map y distance |
| 75 | enemy_5_shield | enemy_state | enemy shield fraction |
| 76 | enemy_5_type_0 | enemy_state | enemy Zealot unit-type bit |
| 77 | enemy_5_type_1 | enemy_state | enemy Stalker unit-type bit |
| 78 | ally_0_last_action_0 | last_action_state | one-hot previous action of ally 0: action 0 |
| 79 | ally_0_last_action_1 | last_action_state | one-hot previous action of ally 0: action 1 |
| 80 | ally_0_last_action_2 | last_action_state | one-hot previous action of ally 0: action 2 |
| 81 | ally_0_last_action_3 | last_action_state | one-hot previous action of ally 0: action 3 |
| 82 | ally_0_last_action_4 | last_action_state | one-hot previous action of ally 0: action 4 |
| 83 | ally_0_last_action_5 | last_action_state | one-hot previous action of ally 0: action 5 |
| 84 | ally_0_last_action_6 | last_action_state | one-hot previous action of ally 0: action 6 |
| 85 | ally_0_last_action_7 | last_action_state | one-hot previous action of ally 0: action 7 |
| 86 | ally_0_last_action_8 | last_action_state | one-hot previous action of ally 0: action 8 |
| 87 | ally_0_last_action_9 | last_action_state | one-hot previous action of ally 0: action 9 |
| 88 | ally_0_last_action_10 | last_action_state | one-hot previous action of ally 0: action 10 |
| 89 | ally_0_last_action_11 | last_action_state | one-hot previous action of ally 0: action 11 |
| 90 | ally_1_last_action_0 | last_action_state | one-hot previous action of ally 1: action 0 |
| 91 | ally_1_last_action_1 | last_action_state | one-hot previous action of ally 1: action 1 |
| 92 | ally_1_last_action_2 | last_action_state | one-hot previous action of ally 1: action 2 |
| 93 | ally_1_last_action_3 | last_action_state | one-hot previous action of ally 1: action 3 |
| 94 | ally_1_last_action_4 | last_action_state | one-hot previous action of ally 1: action 4 |
| 95 | ally_1_last_action_5 | last_action_state | one-hot previous action of ally 1: action 5 |
| 96 | ally_1_last_action_6 | last_action_state | one-hot previous action of ally 1: action 6 |
| 97 | ally_1_last_action_7 | last_action_state | one-hot previous action of ally 1: action 7 |
| 98 | ally_1_last_action_8 | last_action_state | one-hot previous action of ally 1: action 8 |
| 99 | ally_1_last_action_9 | last_action_state | one-hot previous action of ally 1: action 9 |
| 100 | ally_1_last_action_10 | last_action_state | one-hot previous action of ally 1: action 10 |
| 101 | ally_1_last_action_11 | last_action_state | one-hot previous action of ally 1: action 11 |
| 102 | ally_2_last_action_0 | last_action_state | one-hot previous action of ally 2: action 0 |
| 103 | ally_2_last_action_1 | last_action_state | one-hot previous action of ally 2: action 1 |
| 104 | ally_2_last_action_2 | last_action_state | one-hot previous action of ally 2: action 2 |
| 105 | ally_2_last_action_3 | last_action_state | one-hot previous action of ally 2: action 3 |
| 106 | ally_2_last_action_4 | last_action_state | one-hot previous action of ally 2: action 4 |
| 107 | ally_2_last_action_5 | last_action_state | one-hot previous action of ally 2: action 5 |
| 108 | ally_2_last_action_6 | last_action_state | one-hot previous action of ally 2: action 6 |
| 109 | ally_2_last_action_7 | last_action_state | one-hot previous action of ally 2: action 7 |
| 110 | ally_2_last_action_8 | last_action_state | one-hot previous action of ally 2: action 8 |
| 111 | ally_2_last_action_9 | last_action_state | one-hot previous action of ally 2: action 9 |
| 112 | ally_2_last_action_10 | last_action_state | one-hot previous action of ally 2: action 10 |
| 113 | ally_2_last_action_11 | last_action_state | one-hot previous action of ally 2: action 11 |
| 114 | ally_3_last_action_0 | last_action_state | one-hot previous action of ally 3: action 0 |
| 115 | ally_3_last_action_1 | last_action_state | one-hot previous action of ally 3: action 1 |
| 116 | ally_3_last_action_2 | last_action_state | one-hot previous action of ally 3: action 2 |
| 117 | ally_3_last_action_3 | last_action_state | one-hot previous action of ally 3: action 3 |
| 118 | ally_3_last_action_4 | last_action_state | one-hot previous action of ally 3: action 4 |
| 119 | ally_3_last_action_5 | last_action_state | one-hot previous action of ally 3: action 5 |
| 120 | ally_3_last_action_6 | last_action_state | one-hot previous action of ally 3: action 6 |
| 121 | ally_3_last_action_7 | last_action_state | one-hot previous action of ally 3: action 7 |
| 122 | ally_3_last_action_8 | last_action_state | one-hot previous action of ally 3: action 8 |
| 123 | ally_3_last_action_9 | last_action_state | one-hot previous action of ally 3: action 9 |
| 124 | ally_3_last_action_10 | last_action_state | one-hot previous action of ally 3: action 10 |
| 125 | ally_3_last_action_11 | last_action_state | one-hot previous action of ally 3: action 11 |
| 126 | ally_4_last_action_0 | last_action_state | one-hot previous action of ally 4: action 0 |
| 127 | ally_4_last_action_1 | last_action_state | one-hot previous action of ally 4: action 1 |
| 128 | ally_4_last_action_2 | last_action_state | one-hot previous action of ally 4: action 2 |
| 129 | ally_4_last_action_3 | last_action_state | one-hot previous action of ally 4: action 3 |
| 130 | ally_4_last_action_4 | last_action_state | one-hot previous action of ally 4: action 4 |
| 131 | ally_4_last_action_5 | last_action_state | one-hot previous action of ally 4: action 5 |
| 132 | ally_4_last_action_6 | last_action_state | one-hot previous action of ally 4: action 6 |
| 133 | ally_4_last_action_7 | last_action_state | one-hot previous action of ally 4: action 7 |
| 134 | ally_4_last_action_8 | last_action_state | one-hot previous action of ally 4: action 8 |
| 135 | ally_4_last_action_9 | last_action_state | one-hot previous action of ally 4: action 9 |
| 136 | ally_4_last_action_10 | last_action_state | one-hot previous action of ally 4: action 10 |
| 137 | ally_4_last_action_11 | last_action_state | one-hot previous action of ally 4: action 11 |
| 138 | ally_5_last_action_0 | last_action_state | one-hot previous action of ally 5: action 0 |
| 139 | ally_5_last_action_1 | last_action_state | one-hot previous action of ally 5: action 1 |
| 140 | ally_5_last_action_2 | last_action_state | one-hot previous action of ally 5: action 2 |
| 141 | ally_5_last_action_3 | last_action_state | one-hot previous action of ally 5: action 3 |
| 142 | ally_5_last_action_4 | last_action_state | one-hot previous action of ally 5: action 4 |
| 143 | ally_5_last_action_5 | last_action_state | one-hot previous action of ally 5: action 5 |
| 144 | ally_5_last_action_6 | last_action_state | one-hot previous action of ally 5: action 6 |
| 145 | ally_5_last_action_7 | last_action_state | one-hot previous action of ally 5: action 7 |
| 146 | ally_5_last_action_8 | last_action_state | one-hot previous action of ally 5: action 8 |
| 147 | ally_5_last_action_9 | last_action_state | one-hot previous action of ally 5: action 9 |
| 148 | ally_5_last_action_10 | last_action_state | one-hot previous action of ally 5: action 10 |
| 149 | ally_5_last_action_11 | last_action_state | one-hot previous action of ally 5: action 11 |

## 3m

3 allied Marines vs 3 enemy Marines

Shape source: `3m/expert/qmix_2022-04-01_20-04-33/part_0.h5`

### Action Dimensions

| action_id | name | meaning |
| --- | --- | --- |
| 0 | no-op | no-op; usually only available for dead units |
| 1 | stop | stop |
| 2 | move_north | move_north |
| 3 | move_south | move_south |
| 4 | move_east | move_east |
| 5 | move_west | move_west |
| 6 | attack_enemy_0 | attack enemy unit 0 |
| 7 | attack_enemy_1 | attack enemy unit 1 |
| 8 | attack_enemy_2 | attack enemy unit 2 |

### Observation Ranges

| component | range | dim | per_entity_dim |
| --- | --- | --- | --- |
| move_feats | [0, 4] | 4 |  |
| enemy_feats | [4, 19] | 15 | 5 |
| ally_feats | [19, 29] | 10 | 5 |
| own_feats | [29, 30] | 1 |  |

Observation feature names by index:

| index | name | group | meaning |
| --- | --- | --- | --- |
| 0 | move_north | move_feats | whether this movement direction is currently available for this observing agent |
| 1 | move_south | move_feats | whether this movement direction is currently available for this observing agent |
| 2 | move_east | move_feats | whether this movement direction is currently available for this observing agent |
| 3 | move_west | move_feats | whether this movement direction is currently available for this observing agent |
| 4 | enemy_0_available | enemy_feats | whether the corresponding attack action is currently available for this agent, i.e. the enemy is alive and in shooting range |
| 5 | enemy_0_distance | enemy_feats | normalized distance from this agent to the enemy |
| 6 | enemy_0_rel_x | enemy_feats | enemy x position relative to this agent, normalized by sight range |
| 7 | enemy_0_rel_y | enemy_feats | enemy y position relative to this agent, normalized by sight range |
| 8 | enemy_0_health | enemy_feats | enemy health fraction |
| 9 | enemy_1_available | enemy_feats | whether the corresponding attack action is currently available for this agent, i.e. the enemy is alive and in shooting range |
| 10 | enemy_1_distance | enemy_feats | normalized distance from this agent to the enemy |
| 11 | enemy_1_rel_x | enemy_feats | enemy x position relative to this agent, normalized by sight range |
| 12 | enemy_1_rel_y | enemy_feats | enemy y position relative to this agent, normalized by sight range |
| 13 | enemy_1_health | enemy_feats | enemy health fraction |
| 14 | enemy_2_available | enemy_feats | whether the corresponding attack action is currently available for this agent, i.e. the enemy is alive and in shooting range |
| 15 | enemy_2_distance | enemy_feats | normalized distance from this agent to the enemy |
| 16 | enemy_2_rel_x | enemy_feats | enemy x position relative to this agent, normalized by sight range |
| 17 | enemy_2_rel_y | enemy_feats | enemy y position relative to this agent, normalized by sight range |
| 18 | enemy_2_health | enemy_feats | enemy health fraction |
| 19 | ally_slot_0_visible | ally_feats | whether this other allied unit is visible to the observing agent |
| 20 | ally_slot_0_distance | ally_feats | normalized distance from this agent to the ally |
| 21 | ally_slot_0_rel_x | ally_feats | ally x position relative to this agent, normalized by sight range |
| 22 | ally_slot_0_rel_y | ally_feats | ally y position relative to this agent, normalized by sight range |
| 23 | ally_slot_0_health | ally_feats | ally health fraction |
| 24 | ally_slot_1_visible | ally_feats | whether this other allied unit is visible to the observing agent |
| 25 | ally_slot_1_distance | ally_feats | normalized distance from this agent to the ally |
| 26 | ally_slot_1_rel_x | ally_feats | ally x position relative to this agent, normalized by sight range |
| 27 | ally_slot_1_rel_y | ally_feats | ally y position relative to this agent, normalized by sight range |
| 28 | ally_slot_1_health | ally_feats | ally health fraction |
| 29 | own_health | own_feats | this agent's health fraction |

### State Ranges

| component | range | dim | per_entity_dim |
| --- | --- | --- | --- |
| ally_state | [0, 12] | 12 | 4 |
| enemy_state | [12, 21] | 9 | 3 |
| last_action_state | [21, 48] | 27 | 9 |

State feature names by index:

| index | name | group | meaning |
| --- | --- | --- | --- |
| 0 | ally_0_health | ally_state | ally health fraction |
| 1 | ally_0_weapon_cooldown | ally_state | ally weapon cooldown / energy-like combat feature |
| 2 | ally_0_rel_x | ally_state | ally x position relative to map center, normalized by max map x distance |
| 3 | ally_0_rel_y | ally_state | ally y position relative to map center, normalized by max map y distance |
| 4 | ally_1_health | ally_state | ally health fraction |
| 5 | ally_1_weapon_cooldown | ally_state | ally weapon cooldown / energy-like combat feature |
| 6 | ally_1_rel_x | ally_state | ally x position relative to map center, normalized by max map x distance |
| 7 | ally_1_rel_y | ally_state | ally y position relative to map center, normalized by max map y distance |
| 8 | ally_2_health | ally_state | ally health fraction |
| 9 | ally_2_weapon_cooldown | ally_state | ally weapon cooldown / energy-like combat feature |
| 10 | ally_2_rel_x | ally_state | ally x position relative to map center, normalized by max map x distance |
| 11 | ally_2_rel_y | ally_state | ally y position relative to map center, normalized by max map y distance |
| 12 | enemy_0_health | enemy_state | enemy health fraction |
| 13 | enemy_0_rel_x | enemy_state | enemy x position relative to map center, normalized by max map x distance |
| 14 | enemy_0_rel_y | enemy_state | enemy y position relative to map center, normalized by max map y distance |
| 15 | enemy_1_health | enemy_state | enemy health fraction |
| 16 | enemy_1_rel_x | enemy_state | enemy x position relative to map center, normalized by max map x distance |
| 17 | enemy_1_rel_y | enemy_state | enemy y position relative to map center, normalized by max map y distance |
| 18 | enemy_2_health | enemy_state | enemy health fraction |
| 19 | enemy_2_rel_x | enemy_state | enemy x position relative to map center, normalized by max map x distance |
| 20 | enemy_2_rel_y | enemy_state | enemy y position relative to map center, normalized by max map y distance |
| 21 | ally_0_last_action_0 | last_action_state | one-hot previous action of ally 0: action 0 |
| 22 | ally_0_last_action_1 | last_action_state | one-hot previous action of ally 0: action 1 |
| 23 | ally_0_last_action_2 | last_action_state | one-hot previous action of ally 0: action 2 |
| 24 | ally_0_last_action_3 | last_action_state | one-hot previous action of ally 0: action 3 |
| 25 | ally_0_last_action_4 | last_action_state | one-hot previous action of ally 0: action 4 |
| 26 | ally_0_last_action_5 | last_action_state | one-hot previous action of ally 0: action 5 |
| 27 | ally_0_last_action_6 | last_action_state | one-hot previous action of ally 0: action 6 |
| 28 | ally_0_last_action_7 | last_action_state | one-hot previous action of ally 0: action 7 |
| 29 | ally_0_last_action_8 | last_action_state | one-hot previous action of ally 0: action 8 |
| 30 | ally_1_last_action_0 | last_action_state | one-hot previous action of ally 1: action 0 |
| 31 | ally_1_last_action_1 | last_action_state | one-hot previous action of ally 1: action 1 |
| 32 | ally_1_last_action_2 | last_action_state | one-hot previous action of ally 1: action 2 |
| 33 | ally_1_last_action_3 | last_action_state | one-hot previous action of ally 1: action 3 |
| 34 | ally_1_last_action_4 | last_action_state | one-hot previous action of ally 1: action 4 |
| 35 | ally_1_last_action_5 | last_action_state | one-hot previous action of ally 1: action 5 |
| 36 | ally_1_last_action_6 | last_action_state | one-hot previous action of ally 1: action 6 |
| 37 | ally_1_last_action_7 | last_action_state | one-hot previous action of ally 1: action 7 |
| 38 | ally_1_last_action_8 | last_action_state | one-hot previous action of ally 1: action 8 |
| 39 | ally_2_last_action_0 | last_action_state | one-hot previous action of ally 2: action 0 |
| 40 | ally_2_last_action_1 | last_action_state | one-hot previous action of ally 2: action 1 |
| 41 | ally_2_last_action_2 | last_action_state | one-hot previous action of ally 2: action 2 |
| 42 | ally_2_last_action_3 | last_action_state | one-hot previous action of ally 2: action 3 |
| 43 | ally_2_last_action_4 | last_action_state | one-hot previous action of ally 2: action 4 |
| 44 | ally_2_last_action_5 | last_action_state | one-hot previous action of ally 2: action 5 |
| 45 | ally_2_last_action_6 | last_action_state | one-hot previous action of ally 2: action 6 |
| 46 | ally_2_last_action_7 | last_action_state | one-hot previous action of ally 2: action 7 |
| 47 | ally_2_last_action_8 | last_action_state | one-hot previous action of ally 2: action 8 |

## 3s5z

3 allied Stalkers and 5 allied Zealots vs 3 enemy Stalkers and 5 enemy Zealots

Shape source: `3s5z/expert/qmix_2022-04-02_15-07-12/part_0.h5`

### Action Dimensions

| action_id | name | meaning |
| --- | --- | --- |
| 0 | no-op | no-op; usually only available for dead units |
| 1 | stop | stop |
| 2 | move_north | move_north |
| 3 | move_south | move_south |
| 4 | move_east | move_east |
| 5 | move_west | move_west |
| 6 | attack_enemy_0 | attack enemy unit 0 |
| 7 | attack_enemy_1 | attack enemy unit 1 |
| 8 | attack_enemy_2 | attack enemy unit 2 |
| 9 | attack_enemy_3 | attack enemy unit 3 |
| 10 | attack_enemy_4 | attack enemy unit 4 |
| 11 | attack_enemy_5 | attack enemy unit 5 |
| 12 | attack_enemy_6 | attack enemy unit 6 |
| 13 | attack_enemy_7 | attack enemy unit 7 |

### Observation Ranges

| component | range | dim | per_entity_dim |
| --- | --- | --- | --- |
| move_feats | [0, 4] | 4 |  |
| enemy_feats | [4, 68] | 64 | 8 |
| ally_feats | [68, 124] | 56 | 8 |
| own_feats | [124, 128] | 4 |  |

Observation feature names by index:

| index | name | group | meaning |
| --- | --- | --- | --- |
| 0 | move_north | move_feats | whether this movement direction is currently available for this observing agent |
| 1 | move_south | move_feats | whether this movement direction is currently available for this observing agent |
| 2 | move_east | move_feats | whether this movement direction is currently available for this observing agent |
| 3 | move_west | move_feats | whether this movement direction is currently available for this observing agent |
| 4 | enemy_0_available | enemy_feats | whether the corresponding attack action is currently available for this agent, i.e. the enemy is alive and in shooting range |
| 5 | enemy_0_distance | enemy_feats | normalized distance from this agent to the enemy |
| 6 | enemy_0_rel_x | enemy_feats | enemy x position relative to this agent, normalized by sight range |
| 7 | enemy_0_rel_y | enemy_feats | enemy y position relative to this agent, normalized by sight range |
| 8 | enemy_0_health | enemy_feats | enemy health fraction |
| 9 | enemy_0_shield | enemy_feats | enemy shield fraction |
| 10 | enemy_0_type_0 | enemy_feats | enemy Zealot unit-type bit |
| 11 | enemy_0_type_1 | enemy_feats | enemy Stalker unit-type bit |
| 12 | enemy_1_available | enemy_feats | whether the corresponding attack action is currently available for this agent, i.e. the enemy is alive and in shooting range |
| 13 | enemy_1_distance | enemy_feats | normalized distance from this agent to the enemy |
| 14 | enemy_1_rel_x | enemy_feats | enemy x position relative to this agent, normalized by sight range |
| 15 | enemy_1_rel_y | enemy_feats | enemy y position relative to this agent, normalized by sight range |
| 16 | enemy_1_health | enemy_feats | enemy health fraction |
| 17 | enemy_1_shield | enemy_feats | enemy shield fraction |
| 18 | enemy_1_type_0 | enemy_feats | enemy Zealot unit-type bit |
| 19 | enemy_1_type_1 | enemy_feats | enemy Stalker unit-type bit |
| 20 | enemy_2_available | enemy_feats | whether the corresponding attack action is currently available for this agent, i.e. the enemy is alive and in shooting range |
| 21 | enemy_2_distance | enemy_feats | normalized distance from this agent to the enemy |
| 22 | enemy_2_rel_x | enemy_feats | enemy x position relative to this agent, normalized by sight range |
| 23 | enemy_2_rel_y | enemy_feats | enemy y position relative to this agent, normalized by sight range |
| 24 | enemy_2_health | enemy_feats | enemy health fraction |
| 25 | enemy_2_shield | enemy_feats | enemy shield fraction |
| 26 | enemy_2_type_0 | enemy_feats | enemy Zealot unit-type bit |
| 27 | enemy_2_type_1 | enemy_feats | enemy Stalker unit-type bit |
| 28 | enemy_3_available | enemy_feats | whether the corresponding attack action is currently available for this agent, i.e. the enemy is alive and in shooting range |
| 29 | enemy_3_distance | enemy_feats | normalized distance from this agent to the enemy |
| 30 | enemy_3_rel_x | enemy_feats | enemy x position relative to this agent, normalized by sight range |
| 31 | enemy_3_rel_y | enemy_feats | enemy y position relative to this agent, normalized by sight range |
| 32 | enemy_3_health | enemy_feats | enemy health fraction |
| 33 | enemy_3_shield | enemy_feats | enemy shield fraction |
| 34 | enemy_3_type_0 | enemy_feats | enemy Zealot unit-type bit |
| 35 | enemy_3_type_1 | enemy_feats | enemy Stalker unit-type bit |
| 36 | enemy_4_available | enemy_feats | whether the corresponding attack action is currently available for this agent, i.e. the enemy is alive and in shooting range |
| 37 | enemy_4_distance | enemy_feats | normalized distance from this agent to the enemy |
| 38 | enemy_4_rel_x | enemy_feats | enemy x position relative to this agent, normalized by sight range |
| 39 | enemy_4_rel_y | enemy_feats | enemy y position relative to this agent, normalized by sight range |
| 40 | enemy_4_health | enemy_feats | enemy health fraction |
| 41 | enemy_4_shield | enemy_feats | enemy shield fraction |
| 42 | enemy_4_type_0 | enemy_feats | enemy Zealot unit-type bit |
| 43 | enemy_4_type_1 | enemy_feats | enemy Stalker unit-type bit |
| 44 | enemy_5_available | enemy_feats | whether the corresponding attack action is currently available for this agent, i.e. the enemy is alive and in shooting range |
| 45 | enemy_5_distance | enemy_feats | normalized distance from this agent to the enemy |
| 46 | enemy_5_rel_x | enemy_feats | enemy x position relative to this agent, normalized by sight range |
| 47 | enemy_5_rel_y | enemy_feats | enemy y position relative to this agent, normalized by sight range |
| 48 | enemy_5_health | enemy_feats | enemy health fraction |
| 49 | enemy_5_shield | enemy_feats | enemy shield fraction |
| 50 | enemy_5_type_0 | enemy_feats | enemy Zealot unit-type bit |
| 51 | enemy_5_type_1 | enemy_feats | enemy Stalker unit-type bit |
| 52 | enemy_6_available | enemy_feats | whether the corresponding attack action is currently available for this agent, i.e. the enemy is alive and in shooting range |
| 53 | enemy_6_distance | enemy_feats | normalized distance from this agent to the enemy |
| 54 | enemy_6_rel_x | enemy_feats | enemy x position relative to this agent, normalized by sight range |
| 55 | enemy_6_rel_y | enemy_feats | enemy y position relative to this agent, normalized by sight range |
| 56 | enemy_6_health | enemy_feats | enemy health fraction |
| 57 | enemy_6_shield | enemy_feats | enemy shield fraction |
| 58 | enemy_6_type_0 | enemy_feats | enemy Zealot unit-type bit |
| 59 | enemy_6_type_1 | enemy_feats | enemy Stalker unit-type bit |
| 60 | enemy_7_available | enemy_feats | whether the corresponding attack action is currently available for this agent, i.e. the enemy is alive and in shooting range |
| 61 | enemy_7_distance | enemy_feats | normalized distance from this agent to the enemy |
| 62 | enemy_7_rel_x | enemy_feats | enemy x position relative to this agent, normalized by sight range |
| 63 | enemy_7_rel_y | enemy_feats | enemy y position relative to this agent, normalized by sight range |
| 64 | enemy_7_health | enemy_feats | enemy health fraction |
| 65 | enemy_7_shield | enemy_feats | enemy shield fraction |
| 66 | enemy_7_type_0 | enemy_feats | enemy Zealot unit-type bit |
| 67 | enemy_7_type_1 | enemy_feats | enemy Stalker unit-type bit |
| 68 | ally_slot_0_visible | ally_feats | whether this other allied unit is visible to the observing agent |
| 69 | ally_slot_0_distance | ally_feats | normalized distance from this agent to the ally |
| 70 | ally_slot_0_rel_x | ally_feats | ally x position relative to this agent, normalized by sight range |
| 71 | ally_slot_0_rel_y | ally_feats | ally y position relative to this agent, normalized by sight range |
| 72 | ally_slot_0_health | ally_feats | ally health fraction |
| 73 | ally_slot_0_shield | ally_feats | ally shield fraction |
| 74 | ally_slot_0_type_0 | ally_feats | ally Zealot unit-type bit |
| 75 | ally_slot_0_type_1 | ally_feats | ally Stalker unit-type bit |
| 76 | ally_slot_1_visible | ally_feats | whether this other allied unit is visible to the observing agent |
| 77 | ally_slot_1_distance | ally_feats | normalized distance from this agent to the ally |
| 78 | ally_slot_1_rel_x | ally_feats | ally x position relative to this agent, normalized by sight range |
| 79 | ally_slot_1_rel_y | ally_feats | ally y position relative to this agent, normalized by sight range |
| 80 | ally_slot_1_health | ally_feats | ally health fraction |
| 81 | ally_slot_1_shield | ally_feats | ally shield fraction |
| 82 | ally_slot_1_type_0 | ally_feats | ally Zealot unit-type bit |
| 83 | ally_slot_1_type_1 | ally_feats | ally Stalker unit-type bit |
| 84 | ally_slot_2_visible | ally_feats | whether this other allied unit is visible to the observing agent |
| 85 | ally_slot_2_distance | ally_feats | normalized distance from this agent to the ally |
| 86 | ally_slot_2_rel_x | ally_feats | ally x position relative to this agent, normalized by sight range |
| 87 | ally_slot_2_rel_y | ally_feats | ally y position relative to this agent, normalized by sight range |
| 88 | ally_slot_2_health | ally_feats | ally health fraction |
| 89 | ally_slot_2_shield | ally_feats | ally shield fraction |
| 90 | ally_slot_2_type_0 | ally_feats | ally Zealot unit-type bit |
| 91 | ally_slot_2_type_1 | ally_feats | ally Stalker unit-type bit |
| 92 | ally_slot_3_visible | ally_feats | whether this other allied unit is visible to the observing agent |
| 93 | ally_slot_3_distance | ally_feats | normalized distance from this agent to the ally |
| 94 | ally_slot_3_rel_x | ally_feats | ally x position relative to this agent, normalized by sight range |
| 95 | ally_slot_3_rel_y | ally_feats | ally y position relative to this agent, normalized by sight range |
| 96 | ally_slot_3_health | ally_feats | ally health fraction |
| 97 | ally_slot_3_shield | ally_feats | ally shield fraction |
| 98 | ally_slot_3_type_0 | ally_feats | ally Zealot unit-type bit |
| 99 | ally_slot_3_type_1 | ally_feats | ally Stalker unit-type bit |
| 100 | ally_slot_4_visible | ally_feats | whether this other allied unit is visible to the observing agent |
| 101 | ally_slot_4_distance | ally_feats | normalized distance from this agent to the ally |
| 102 | ally_slot_4_rel_x | ally_feats | ally x position relative to this agent, normalized by sight range |
| 103 | ally_slot_4_rel_y | ally_feats | ally y position relative to this agent, normalized by sight range |
| 104 | ally_slot_4_health | ally_feats | ally health fraction |
| 105 | ally_slot_4_shield | ally_feats | ally shield fraction |
| 106 | ally_slot_4_type_0 | ally_feats | ally Zealot unit-type bit |
| 107 | ally_slot_4_type_1 | ally_feats | ally Stalker unit-type bit |
| 108 | ally_slot_5_visible | ally_feats | whether this other allied unit is visible to the observing agent |
| 109 | ally_slot_5_distance | ally_feats | normalized distance from this agent to the ally |
| 110 | ally_slot_5_rel_x | ally_feats | ally x position relative to this agent, normalized by sight range |
| 111 | ally_slot_5_rel_y | ally_feats | ally y position relative to this agent, normalized by sight range |
| 112 | ally_slot_5_health | ally_feats | ally health fraction |
| 113 | ally_slot_5_shield | ally_feats | ally shield fraction |
| 114 | ally_slot_5_type_0 | ally_feats | ally Zealot unit-type bit |
| 115 | ally_slot_5_type_1 | ally_feats | ally Stalker unit-type bit |
| 116 | ally_slot_6_visible | ally_feats | whether this other allied unit is visible to the observing agent |
| 117 | ally_slot_6_distance | ally_feats | normalized distance from this agent to the ally |
| 118 | ally_slot_6_rel_x | ally_feats | ally x position relative to this agent, normalized by sight range |
| 119 | ally_slot_6_rel_y | ally_feats | ally y position relative to this agent, normalized by sight range |
| 120 | ally_slot_6_health | ally_feats | ally health fraction |
| 121 | ally_slot_6_shield | ally_feats | ally shield fraction |
| 122 | ally_slot_6_type_0 | ally_feats | ally Zealot unit-type bit |
| 123 | ally_slot_6_type_1 | ally_feats | ally Stalker unit-type bit |
| 124 | own_health | own_feats | this agent's health fraction |
| 125 | own_shield | own_feats | this agent's shield fraction |
| 126 | own_type_0 | own_feats | this agent's Zealot unit-type bit |
| 127 | own_type_1 | own_feats | this agent's Stalker unit-type bit |

### State Ranges

| component | range | dim | per_entity_dim |
| --- | --- | --- | --- |
| ally_state | [0, 56] | 56 | 7 |
| enemy_state | [56, 104] | 48 | 6 |
| last_action_state | [104, 216] | 112 | 14 |

State feature names by index:

| index | name | group | meaning |
| --- | --- | --- | --- |
| 0 | ally_0_health | ally_state | ally health fraction |
| 1 | ally_0_weapon_cooldown | ally_state | ally weapon cooldown / energy-like combat feature |
| 2 | ally_0_rel_x | ally_state | ally x position relative to map center, normalized by max map x distance |
| 3 | ally_0_rel_y | ally_state | ally y position relative to map center, normalized by max map y distance |
| 4 | ally_0_shield | ally_state | ally shield fraction |
| 5 | ally_0_type_0 | ally_state | ally Zealot unit-type bit |
| 6 | ally_0_type_1 | ally_state | ally Stalker unit-type bit |
| 7 | ally_1_health | ally_state | ally health fraction |
| 8 | ally_1_weapon_cooldown | ally_state | ally weapon cooldown / energy-like combat feature |
| 9 | ally_1_rel_x | ally_state | ally x position relative to map center, normalized by max map x distance |
| 10 | ally_1_rel_y | ally_state | ally y position relative to map center, normalized by max map y distance |
| 11 | ally_1_shield | ally_state | ally shield fraction |
| 12 | ally_1_type_0 | ally_state | ally Zealot unit-type bit |
| 13 | ally_1_type_1 | ally_state | ally Stalker unit-type bit |
| 14 | ally_2_health | ally_state | ally health fraction |
| 15 | ally_2_weapon_cooldown | ally_state | ally weapon cooldown / energy-like combat feature |
| 16 | ally_2_rel_x | ally_state | ally x position relative to map center, normalized by max map x distance |
| 17 | ally_2_rel_y | ally_state | ally y position relative to map center, normalized by max map y distance |
| 18 | ally_2_shield | ally_state | ally shield fraction |
| 19 | ally_2_type_0 | ally_state | ally Zealot unit-type bit |
| 20 | ally_2_type_1 | ally_state | ally Stalker unit-type bit |
| 21 | ally_3_health | ally_state | ally health fraction |
| 22 | ally_3_weapon_cooldown | ally_state | ally weapon cooldown / energy-like combat feature |
| 23 | ally_3_rel_x | ally_state | ally x position relative to map center, normalized by max map x distance |
| 24 | ally_3_rel_y | ally_state | ally y position relative to map center, normalized by max map y distance |
| 25 | ally_3_shield | ally_state | ally shield fraction |
| 26 | ally_3_type_0 | ally_state | ally Zealot unit-type bit |
| 27 | ally_3_type_1 | ally_state | ally Stalker unit-type bit |
| 28 | ally_4_health | ally_state | ally health fraction |
| 29 | ally_4_weapon_cooldown | ally_state | ally weapon cooldown / energy-like combat feature |
| 30 | ally_4_rel_x | ally_state | ally x position relative to map center, normalized by max map x distance |
| 31 | ally_4_rel_y | ally_state | ally y position relative to map center, normalized by max map y distance |
| 32 | ally_4_shield | ally_state | ally shield fraction |
| 33 | ally_4_type_0 | ally_state | ally Zealot unit-type bit |
| 34 | ally_4_type_1 | ally_state | ally Stalker unit-type bit |
| 35 | ally_5_health | ally_state | ally health fraction |
| 36 | ally_5_weapon_cooldown | ally_state | ally weapon cooldown / energy-like combat feature |
| 37 | ally_5_rel_x | ally_state | ally x position relative to map center, normalized by max map x distance |
| 38 | ally_5_rel_y | ally_state | ally y position relative to map center, normalized by max map y distance |
| 39 | ally_5_shield | ally_state | ally shield fraction |
| 40 | ally_5_type_0 | ally_state | ally Zealot unit-type bit |
| 41 | ally_5_type_1 | ally_state | ally Stalker unit-type bit |
| 42 | ally_6_health | ally_state | ally health fraction |
| 43 | ally_6_weapon_cooldown | ally_state | ally weapon cooldown / energy-like combat feature |
| 44 | ally_6_rel_x | ally_state | ally x position relative to map center, normalized by max map x distance |
| 45 | ally_6_rel_y | ally_state | ally y position relative to map center, normalized by max map y distance |
| 46 | ally_6_shield | ally_state | ally shield fraction |
| 47 | ally_6_type_0 | ally_state | ally Zealot unit-type bit |
| 48 | ally_6_type_1 | ally_state | ally Stalker unit-type bit |
| 49 | ally_7_health | ally_state | ally health fraction |
| 50 | ally_7_weapon_cooldown | ally_state | ally weapon cooldown / energy-like combat feature |
| 51 | ally_7_rel_x | ally_state | ally x position relative to map center, normalized by max map x distance |
| 52 | ally_7_rel_y | ally_state | ally y position relative to map center, normalized by max map y distance |
| 53 | ally_7_shield | ally_state | ally shield fraction |
| 54 | ally_7_type_0 | ally_state | ally Zealot unit-type bit |
| 55 | ally_7_type_1 | ally_state | ally Stalker unit-type bit |
| 56 | enemy_0_health | enemy_state | enemy health fraction |
| 57 | enemy_0_rel_x | enemy_state | enemy x position relative to map center, normalized by max map x distance |
| 58 | enemy_0_rel_y | enemy_state | enemy y position relative to map center, normalized by max map y distance |
| 59 | enemy_0_shield | enemy_state | enemy shield fraction |
| 60 | enemy_0_type_0 | enemy_state | enemy Zealot unit-type bit |
| 61 | enemy_0_type_1 | enemy_state | enemy Stalker unit-type bit |
| 62 | enemy_1_health | enemy_state | enemy health fraction |
| 63 | enemy_1_rel_x | enemy_state | enemy x position relative to map center, normalized by max map x distance |
| 64 | enemy_1_rel_y | enemy_state | enemy y position relative to map center, normalized by max map y distance |
| 65 | enemy_1_shield | enemy_state | enemy shield fraction |
| 66 | enemy_1_type_0 | enemy_state | enemy Zealot unit-type bit |
| 67 | enemy_1_type_1 | enemy_state | enemy Stalker unit-type bit |
| 68 | enemy_2_health | enemy_state | enemy health fraction |
| 69 | enemy_2_rel_x | enemy_state | enemy x position relative to map center, normalized by max map x distance |
| 70 | enemy_2_rel_y | enemy_state | enemy y position relative to map center, normalized by max map y distance |
| 71 | enemy_2_shield | enemy_state | enemy shield fraction |
| 72 | enemy_2_type_0 | enemy_state | enemy Zealot unit-type bit |
| 73 | enemy_2_type_1 | enemy_state | enemy Stalker unit-type bit |
| 74 | enemy_3_health | enemy_state | enemy health fraction |
| 75 | enemy_3_rel_x | enemy_state | enemy x position relative to map center, normalized by max map x distance |
| 76 | enemy_3_rel_y | enemy_state | enemy y position relative to map center, normalized by max map y distance |
| 77 | enemy_3_shield | enemy_state | enemy shield fraction |
| 78 | enemy_3_type_0 | enemy_state | enemy Zealot unit-type bit |
| 79 | enemy_3_type_1 | enemy_state | enemy Stalker unit-type bit |
| 80 | enemy_4_health | enemy_state | enemy health fraction |
| 81 | enemy_4_rel_x | enemy_state | enemy x position relative to map center, normalized by max map x distance |
| 82 | enemy_4_rel_y | enemy_state | enemy y position relative to map center, normalized by max map y distance |
| 83 | enemy_4_shield | enemy_state | enemy shield fraction |
| 84 | enemy_4_type_0 | enemy_state | enemy Zealot unit-type bit |
| 85 | enemy_4_type_1 | enemy_state | enemy Stalker unit-type bit |
| 86 | enemy_5_health | enemy_state | enemy health fraction |
| 87 | enemy_5_rel_x | enemy_state | enemy x position relative to map center, normalized by max map x distance |
| 88 | enemy_5_rel_y | enemy_state | enemy y position relative to map center, normalized by max map y distance |
| 89 | enemy_5_shield | enemy_state | enemy shield fraction |
| 90 | enemy_5_type_0 | enemy_state | enemy Zealot unit-type bit |
| 91 | enemy_5_type_1 | enemy_state | enemy Stalker unit-type bit |
| 92 | enemy_6_health | enemy_state | enemy health fraction |
| 93 | enemy_6_rel_x | enemy_state | enemy x position relative to map center, normalized by max map x distance |
| 94 | enemy_6_rel_y | enemy_state | enemy y position relative to map center, normalized by max map y distance |
| 95 | enemy_6_shield | enemy_state | enemy shield fraction |
| 96 | enemy_6_type_0 | enemy_state | enemy Zealot unit-type bit |
| 97 | enemy_6_type_1 | enemy_state | enemy Stalker unit-type bit |
| 98 | enemy_7_health | enemy_state | enemy health fraction |
| 99 | enemy_7_rel_x | enemy_state | enemy x position relative to map center, normalized by max map x distance |
| 100 | enemy_7_rel_y | enemy_state | enemy y position relative to map center, normalized by max map y distance |
| 101 | enemy_7_shield | enemy_state | enemy shield fraction |
| 102 | enemy_7_type_0 | enemy_state | enemy Zealot unit-type bit |
| 103 | enemy_7_type_1 | enemy_state | enemy Stalker unit-type bit |
| 104 | ally_0_last_action_0 | last_action_state | one-hot previous action of ally 0: action 0 |
| 105 | ally_0_last_action_1 | last_action_state | one-hot previous action of ally 0: action 1 |
| 106 | ally_0_last_action_2 | last_action_state | one-hot previous action of ally 0: action 2 |
| 107 | ally_0_last_action_3 | last_action_state | one-hot previous action of ally 0: action 3 |
| 108 | ally_0_last_action_4 | last_action_state | one-hot previous action of ally 0: action 4 |
| 109 | ally_0_last_action_5 | last_action_state | one-hot previous action of ally 0: action 5 |
| 110 | ally_0_last_action_6 | last_action_state | one-hot previous action of ally 0: action 6 |
| 111 | ally_0_last_action_7 | last_action_state | one-hot previous action of ally 0: action 7 |
| 112 | ally_0_last_action_8 | last_action_state | one-hot previous action of ally 0: action 8 |
| 113 | ally_0_last_action_9 | last_action_state | one-hot previous action of ally 0: action 9 |
| 114 | ally_0_last_action_10 | last_action_state | one-hot previous action of ally 0: action 10 |
| 115 | ally_0_last_action_11 | last_action_state | one-hot previous action of ally 0: action 11 |
| 116 | ally_0_last_action_12 | last_action_state | one-hot previous action of ally 0: action 12 |
| 117 | ally_0_last_action_13 | last_action_state | one-hot previous action of ally 0: action 13 |
| 118 | ally_1_last_action_0 | last_action_state | one-hot previous action of ally 1: action 0 |
| 119 | ally_1_last_action_1 | last_action_state | one-hot previous action of ally 1: action 1 |
| 120 | ally_1_last_action_2 | last_action_state | one-hot previous action of ally 1: action 2 |
| 121 | ally_1_last_action_3 | last_action_state | one-hot previous action of ally 1: action 3 |
| 122 | ally_1_last_action_4 | last_action_state | one-hot previous action of ally 1: action 4 |
| 123 | ally_1_last_action_5 | last_action_state | one-hot previous action of ally 1: action 5 |
| 124 | ally_1_last_action_6 | last_action_state | one-hot previous action of ally 1: action 6 |
| 125 | ally_1_last_action_7 | last_action_state | one-hot previous action of ally 1: action 7 |
| 126 | ally_1_last_action_8 | last_action_state | one-hot previous action of ally 1: action 8 |
| 127 | ally_1_last_action_9 | last_action_state | one-hot previous action of ally 1: action 9 |
| 128 | ally_1_last_action_10 | last_action_state | one-hot previous action of ally 1: action 10 |
| 129 | ally_1_last_action_11 | last_action_state | one-hot previous action of ally 1: action 11 |
| 130 | ally_1_last_action_12 | last_action_state | one-hot previous action of ally 1: action 12 |
| 131 | ally_1_last_action_13 | last_action_state | one-hot previous action of ally 1: action 13 |
| 132 | ally_2_last_action_0 | last_action_state | one-hot previous action of ally 2: action 0 |
| 133 | ally_2_last_action_1 | last_action_state | one-hot previous action of ally 2: action 1 |
| 134 | ally_2_last_action_2 | last_action_state | one-hot previous action of ally 2: action 2 |
| 135 | ally_2_last_action_3 | last_action_state | one-hot previous action of ally 2: action 3 |
| 136 | ally_2_last_action_4 | last_action_state | one-hot previous action of ally 2: action 4 |
| 137 | ally_2_last_action_5 | last_action_state | one-hot previous action of ally 2: action 5 |
| 138 | ally_2_last_action_6 | last_action_state | one-hot previous action of ally 2: action 6 |
| 139 | ally_2_last_action_7 | last_action_state | one-hot previous action of ally 2: action 7 |
| 140 | ally_2_last_action_8 | last_action_state | one-hot previous action of ally 2: action 8 |
| 141 | ally_2_last_action_9 | last_action_state | one-hot previous action of ally 2: action 9 |
| 142 | ally_2_last_action_10 | last_action_state | one-hot previous action of ally 2: action 10 |
| 143 | ally_2_last_action_11 | last_action_state | one-hot previous action of ally 2: action 11 |
| 144 | ally_2_last_action_12 | last_action_state | one-hot previous action of ally 2: action 12 |
| 145 | ally_2_last_action_13 | last_action_state | one-hot previous action of ally 2: action 13 |
| 146 | ally_3_last_action_0 | last_action_state | one-hot previous action of ally 3: action 0 |
| 147 | ally_3_last_action_1 | last_action_state | one-hot previous action of ally 3: action 1 |
| 148 | ally_3_last_action_2 | last_action_state | one-hot previous action of ally 3: action 2 |
| 149 | ally_3_last_action_3 | last_action_state | one-hot previous action of ally 3: action 3 |
| 150 | ally_3_last_action_4 | last_action_state | one-hot previous action of ally 3: action 4 |
| 151 | ally_3_last_action_5 | last_action_state | one-hot previous action of ally 3: action 5 |
| 152 | ally_3_last_action_6 | last_action_state | one-hot previous action of ally 3: action 6 |
| 153 | ally_3_last_action_7 | last_action_state | one-hot previous action of ally 3: action 7 |
| 154 | ally_3_last_action_8 | last_action_state | one-hot previous action of ally 3: action 8 |
| 155 | ally_3_last_action_9 | last_action_state | one-hot previous action of ally 3: action 9 |
| 156 | ally_3_last_action_10 | last_action_state | one-hot previous action of ally 3: action 10 |
| 157 | ally_3_last_action_11 | last_action_state | one-hot previous action of ally 3: action 11 |
| 158 | ally_3_last_action_12 | last_action_state | one-hot previous action of ally 3: action 12 |
| 159 | ally_3_last_action_13 | last_action_state | one-hot previous action of ally 3: action 13 |
| 160 | ally_4_last_action_0 | last_action_state | one-hot previous action of ally 4: action 0 |
| 161 | ally_4_last_action_1 | last_action_state | one-hot previous action of ally 4: action 1 |
| 162 | ally_4_last_action_2 | last_action_state | one-hot previous action of ally 4: action 2 |
| 163 | ally_4_last_action_3 | last_action_state | one-hot previous action of ally 4: action 3 |
| 164 | ally_4_last_action_4 | last_action_state | one-hot previous action of ally 4: action 4 |
| 165 | ally_4_last_action_5 | last_action_state | one-hot previous action of ally 4: action 5 |
| 166 | ally_4_last_action_6 | last_action_state | one-hot previous action of ally 4: action 6 |
| 167 | ally_4_last_action_7 | last_action_state | one-hot previous action of ally 4: action 7 |
| 168 | ally_4_last_action_8 | last_action_state | one-hot previous action of ally 4: action 8 |
| 169 | ally_4_last_action_9 | last_action_state | one-hot previous action of ally 4: action 9 |
| 170 | ally_4_last_action_10 | last_action_state | one-hot previous action of ally 4: action 10 |
| 171 | ally_4_last_action_11 | last_action_state | one-hot previous action of ally 4: action 11 |
| 172 | ally_4_last_action_12 | last_action_state | one-hot previous action of ally 4: action 12 |
| 173 | ally_4_last_action_13 | last_action_state | one-hot previous action of ally 4: action 13 |
| 174 | ally_5_last_action_0 | last_action_state | one-hot previous action of ally 5: action 0 |
| 175 | ally_5_last_action_1 | last_action_state | one-hot previous action of ally 5: action 1 |
| 176 | ally_5_last_action_2 | last_action_state | one-hot previous action of ally 5: action 2 |
| 177 | ally_5_last_action_3 | last_action_state | one-hot previous action of ally 5: action 3 |
| 178 | ally_5_last_action_4 | last_action_state | one-hot previous action of ally 5: action 4 |
| 179 | ally_5_last_action_5 | last_action_state | one-hot previous action of ally 5: action 5 |
| 180 | ally_5_last_action_6 | last_action_state | one-hot previous action of ally 5: action 6 |
| 181 | ally_5_last_action_7 | last_action_state | one-hot previous action of ally 5: action 7 |
| 182 | ally_5_last_action_8 | last_action_state | one-hot previous action of ally 5: action 8 |
| 183 | ally_5_last_action_9 | last_action_state | one-hot previous action of ally 5: action 9 |
| 184 | ally_5_last_action_10 | last_action_state | one-hot previous action of ally 5: action 10 |
| 185 | ally_5_last_action_11 | last_action_state | one-hot previous action of ally 5: action 11 |
| 186 | ally_5_last_action_12 | last_action_state | one-hot previous action of ally 5: action 12 |
| 187 | ally_5_last_action_13 | last_action_state | one-hot previous action of ally 5: action 13 |
| 188 | ally_6_last_action_0 | last_action_state | one-hot previous action of ally 6: action 0 |
| 189 | ally_6_last_action_1 | last_action_state | one-hot previous action of ally 6: action 1 |
| 190 | ally_6_last_action_2 | last_action_state | one-hot previous action of ally 6: action 2 |
| 191 | ally_6_last_action_3 | last_action_state | one-hot previous action of ally 6: action 3 |
| 192 | ally_6_last_action_4 | last_action_state | one-hot previous action of ally 6: action 4 |
| 193 | ally_6_last_action_5 | last_action_state | one-hot previous action of ally 6: action 5 |
| 194 | ally_6_last_action_6 | last_action_state | one-hot previous action of ally 6: action 6 |
| 195 | ally_6_last_action_7 | last_action_state | one-hot previous action of ally 6: action 7 |
| 196 | ally_6_last_action_8 | last_action_state | one-hot previous action of ally 6: action 8 |
| 197 | ally_6_last_action_9 | last_action_state | one-hot previous action of ally 6: action 9 |
| 198 | ally_6_last_action_10 | last_action_state | one-hot previous action of ally 6: action 10 |
| 199 | ally_6_last_action_11 | last_action_state | one-hot previous action of ally 6: action 11 |
| 200 | ally_6_last_action_12 | last_action_state | one-hot previous action of ally 6: action 12 |
| 201 | ally_6_last_action_13 | last_action_state | one-hot previous action of ally 6: action 13 |
| 202 | ally_7_last_action_0 | last_action_state | one-hot previous action of ally 7: action 0 |
| 203 | ally_7_last_action_1 | last_action_state | one-hot previous action of ally 7: action 1 |
| 204 | ally_7_last_action_2 | last_action_state | one-hot previous action of ally 7: action 2 |
| 205 | ally_7_last_action_3 | last_action_state | one-hot previous action of ally 7: action 3 |
| 206 | ally_7_last_action_4 | last_action_state | one-hot previous action of ally 7: action 4 |
| 207 | ally_7_last_action_5 | last_action_state | one-hot previous action of ally 7: action 5 |
| 208 | ally_7_last_action_6 | last_action_state | one-hot previous action of ally 7: action 6 |
| 209 | ally_7_last_action_7 | last_action_state | one-hot previous action of ally 7: action 7 |
| 210 | ally_7_last_action_8 | last_action_state | one-hot previous action of ally 7: action 8 |
| 211 | ally_7_last_action_9 | last_action_state | one-hot previous action of ally 7: action 9 |
| 212 | ally_7_last_action_10 | last_action_state | one-hot previous action of ally 7: action 10 |
| 213 | ally_7_last_action_11 | last_action_state | one-hot previous action of ally 7: action 11 |
| 214 | ally_7_last_action_12 | last_action_state | one-hot previous action of ally 7: action 12 |
| 215 | ally_7_last_action_13 | last_action_state | one-hot previous action of ally 7: action 13 |

## 5m

5 allied Marines vs 5 enemy Marines

Shape source: `5m/expert/qmix_2022-04-01_20-04-46/part_0.h5`

### Action Dimensions

| action_id | name | meaning |
| --- | --- | --- |
| 0 | no-op | no-op; usually only available for dead units |
| 1 | stop | stop |
| 2 | move_north | move_north |
| 3 | move_south | move_south |
| 4 | move_east | move_east |
| 5 | move_west | move_west |
| 6 | attack_enemy_0 | attack enemy unit 0 |
| 7 | attack_enemy_1 | attack enemy unit 1 |
| 8 | attack_enemy_2 | attack enemy unit 2 |
| 9 | attack_enemy_3 | attack enemy unit 3 |
| 10 | attack_enemy_4 | attack enemy unit 4 |

### Observation Ranges

| component | range | dim | per_entity_dim |
| --- | --- | --- | --- |
| move_feats | [0, 4] | 4 |  |
| enemy_feats | [4, 29] | 25 | 5 |
| ally_feats | [29, 49] | 20 | 5 |
| own_feats | [49, 50] | 1 |  |

Observation feature names by index:

| index | name | group | meaning |
| --- | --- | --- | --- |
| 0 | move_north | move_feats | whether this movement direction is currently available for this observing agent |
| 1 | move_south | move_feats | whether this movement direction is currently available for this observing agent |
| 2 | move_east | move_feats | whether this movement direction is currently available for this observing agent |
| 3 | move_west | move_feats | whether this movement direction is currently available for this observing agent |
| 4 | enemy_0_available | enemy_feats | whether the corresponding attack action is currently available for this agent, i.e. the enemy is alive and in shooting range |
| 5 | enemy_0_distance | enemy_feats | normalized distance from this agent to the enemy |
| 6 | enemy_0_rel_x | enemy_feats | enemy x position relative to this agent, normalized by sight range |
| 7 | enemy_0_rel_y | enemy_feats | enemy y position relative to this agent, normalized by sight range |
| 8 | enemy_0_health | enemy_feats | enemy health fraction |
| 9 | enemy_1_available | enemy_feats | whether the corresponding attack action is currently available for this agent, i.e. the enemy is alive and in shooting range |
| 10 | enemy_1_distance | enemy_feats | normalized distance from this agent to the enemy |
| 11 | enemy_1_rel_x | enemy_feats | enemy x position relative to this agent, normalized by sight range |
| 12 | enemy_1_rel_y | enemy_feats | enemy y position relative to this agent, normalized by sight range |
| 13 | enemy_1_health | enemy_feats | enemy health fraction |
| 14 | enemy_2_available | enemy_feats | whether the corresponding attack action is currently available for this agent, i.e. the enemy is alive and in shooting range |
| 15 | enemy_2_distance | enemy_feats | normalized distance from this agent to the enemy |
| 16 | enemy_2_rel_x | enemy_feats | enemy x position relative to this agent, normalized by sight range |
| 17 | enemy_2_rel_y | enemy_feats | enemy y position relative to this agent, normalized by sight range |
| 18 | enemy_2_health | enemy_feats | enemy health fraction |
| 19 | enemy_3_available | enemy_feats | whether the corresponding attack action is currently available for this agent, i.e. the enemy is alive and in shooting range |
| 20 | enemy_3_distance | enemy_feats | normalized distance from this agent to the enemy |
| 21 | enemy_3_rel_x | enemy_feats | enemy x position relative to this agent, normalized by sight range |
| 22 | enemy_3_rel_y | enemy_feats | enemy y position relative to this agent, normalized by sight range |
| 23 | enemy_3_health | enemy_feats | enemy health fraction |
| 24 | enemy_4_available | enemy_feats | whether the corresponding attack action is currently available for this agent, i.e. the enemy is alive and in shooting range |
| 25 | enemy_4_distance | enemy_feats | normalized distance from this agent to the enemy |
| 26 | enemy_4_rel_x | enemy_feats | enemy x position relative to this agent, normalized by sight range |
| 27 | enemy_4_rel_y | enemy_feats | enemy y position relative to this agent, normalized by sight range |
| 28 | enemy_4_health | enemy_feats | enemy health fraction |
| 29 | ally_slot_0_visible | ally_feats | whether this other allied unit is visible to the observing agent |
| 30 | ally_slot_0_distance | ally_feats | normalized distance from this agent to the ally |
| 31 | ally_slot_0_rel_x | ally_feats | ally x position relative to this agent, normalized by sight range |
| 32 | ally_slot_0_rel_y | ally_feats | ally y position relative to this agent, normalized by sight range |
| 33 | ally_slot_0_health | ally_feats | ally health fraction |
| 34 | ally_slot_1_visible | ally_feats | whether this other allied unit is visible to the observing agent |
| 35 | ally_slot_1_distance | ally_feats | normalized distance from this agent to the ally |
| 36 | ally_slot_1_rel_x | ally_feats | ally x position relative to this agent, normalized by sight range |
| 37 | ally_slot_1_rel_y | ally_feats | ally y position relative to this agent, normalized by sight range |
| 38 | ally_slot_1_health | ally_feats | ally health fraction |
| 39 | ally_slot_2_visible | ally_feats | whether this other allied unit is visible to the observing agent |
| 40 | ally_slot_2_distance | ally_feats | normalized distance from this agent to the ally |
| 41 | ally_slot_2_rel_x | ally_feats | ally x position relative to this agent, normalized by sight range |
| 42 | ally_slot_2_rel_y | ally_feats | ally y position relative to this agent, normalized by sight range |
| 43 | ally_slot_2_health | ally_feats | ally health fraction |
| 44 | ally_slot_3_visible | ally_feats | whether this other allied unit is visible to the observing agent |
| 45 | ally_slot_3_distance | ally_feats | normalized distance from this agent to the ally |
| 46 | ally_slot_3_rel_x | ally_feats | ally x position relative to this agent, normalized by sight range |
| 47 | ally_slot_3_rel_y | ally_feats | ally y position relative to this agent, normalized by sight range |
| 48 | ally_slot_3_health | ally_feats | ally health fraction |
| 49 | own_health | own_feats | this agent's health fraction |

### State Ranges

| component | range | dim | per_entity_dim |
| --- | --- | --- | --- |
| ally_state | [0, 20] | 20 | 4 |
| enemy_state | [20, 35] | 15 | 3 |
| last_action_state | [35, 90] | 55 | 11 |

State feature names by index:

| index | name | group | meaning |
| --- | --- | --- | --- |
| 0 | ally_0_health | ally_state | ally health fraction |
| 1 | ally_0_weapon_cooldown | ally_state | ally weapon cooldown / energy-like combat feature |
| 2 | ally_0_rel_x | ally_state | ally x position relative to map center, normalized by max map x distance |
| 3 | ally_0_rel_y | ally_state | ally y position relative to map center, normalized by max map y distance |
| 4 | ally_1_health | ally_state | ally health fraction |
| 5 | ally_1_weapon_cooldown | ally_state | ally weapon cooldown / energy-like combat feature |
| 6 | ally_1_rel_x | ally_state | ally x position relative to map center, normalized by max map x distance |
| 7 | ally_1_rel_y | ally_state | ally y position relative to map center, normalized by max map y distance |
| 8 | ally_2_health | ally_state | ally health fraction |
| 9 | ally_2_weapon_cooldown | ally_state | ally weapon cooldown / energy-like combat feature |
| 10 | ally_2_rel_x | ally_state | ally x position relative to map center, normalized by max map x distance |
| 11 | ally_2_rel_y | ally_state | ally y position relative to map center, normalized by max map y distance |
| 12 | ally_3_health | ally_state | ally health fraction |
| 13 | ally_3_weapon_cooldown | ally_state | ally weapon cooldown / energy-like combat feature |
| 14 | ally_3_rel_x | ally_state | ally x position relative to map center, normalized by max map x distance |
| 15 | ally_3_rel_y | ally_state | ally y position relative to map center, normalized by max map y distance |
| 16 | ally_4_health | ally_state | ally health fraction |
| 17 | ally_4_weapon_cooldown | ally_state | ally weapon cooldown / energy-like combat feature |
| 18 | ally_4_rel_x | ally_state | ally x position relative to map center, normalized by max map x distance |
| 19 | ally_4_rel_y | ally_state | ally y position relative to map center, normalized by max map y distance |
| 20 | enemy_0_health | enemy_state | enemy health fraction |
| 21 | enemy_0_rel_x | enemy_state | enemy x position relative to map center, normalized by max map x distance |
| 22 | enemy_0_rel_y | enemy_state | enemy y position relative to map center, normalized by max map y distance |
| 23 | enemy_1_health | enemy_state | enemy health fraction |
| 24 | enemy_1_rel_x | enemy_state | enemy x position relative to map center, normalized by max map x distance |
| 25 | enemy_1_rel_y | enemy_state | enemy y position relative to map center, normalized by max map y distance |
| 26 | enemy_2_health | enemy_state | enemy health fraction |
| 27 | enemy_2_rel_x | enemy_state | enemy x position relative to map center, normalized by max map x distance |
| 28 | enemy_2_rel_y | enemy_state | enemy y position relative to map center, normalized by max map y distance |
| 29 | enemy_3_health | enemy_state | enemy health fraction |
| 30 | enemy_3_rel_x | enemy_state | enemy x position relative to map center, normalized by max map x distance |
| 31 | enemy_3_rel_y | enemy_state | enemy y position relative to map center, normalized by max map y distance |
| 32 | enemy_4_health | enemy_state | enemy health fraction |
| 33 | enemy_4_rel_x | enemy_state | enemy x position relative to map center, normalized by max map x distance |
| 34 | enemy_4_rel_y | enemy_state | enemy y position relative to map center, normalized by max map y distance |
| 35 | ally_0_last_action_0 | last_action_state | one-hot previous action of ally 0: action 0 |
| 36 | ally_0_last_action_1 | last_action_state | one-hot previous action of ally 0: action 1 |
| 37 | ally_0_last_action_2 | last_action_state | one-hot previous action of ally 0: action 2 |
| 38 | ally_0_last_action_3 | last_action_state | one-hot previous action of ally 0: action 3 |
| 39 | ally_0_last_action_4 | last_action_state | one-hot previous action of ally 0: action 4 |
| 40 | ally_0_last_action_5 | last_action_state | one-hot previous action of ally 0: action 5 |
| 41 | ally_0_last_action_6 | last_action_state | one-hot previous action of ally 0: action 6 |
| 42 | ally_0_last_action_7 | last_action_state | one-hot previous action of ally 0: action 7 |
| 43 | ally_0_last_action_8 | last_action_state | one-hot previous action of ally 0: action 8 |
| 44 | ally_0_last_action_9 | last_action_state | one-hot previous action of ally 0: action 9 |
| 45 | ally_0_last_action_10 | last_action_state | one-hot previous action of ally 0: action 10 |
| 46 | ally_1_last_action_0 | last_action_state | one-hot previous action of ally 1: action 0 |
| 47 | ally_1_last_action_1 | last_action_state | one-hot previous action of ally 1: action 1 |
| 48 | ally_1_last_action_2 | last_action_state | one-hot previous action of ally 1: action 2 |
| 49 | ally_1_last_action_3 | last_action_state | one-hot previous action of ally 1: action 3 |
| 50 | ally_1_last_action_4 | last_action_state | one-hot previous action of ally 1: action 4 |
| 51 | ally_1_last_action_5 | last_action_state | one-hot previous action of ally 1: action 5 |
| 52 | ally_1_last_action_6 | last_action_state | one-hot previous action of ally 1: action 6 |
| 53 | ally_1_last_action_7 | last_action_state | one-hot previous action of ally 1: action 7 |
| 54 | ally_1_last_action_8 | last_action_state | one-hot previous action of ally 1: action 8 |
| 55 | ally_1_last_action_9 | last_action_state | one-hot previous action of ally 1: action 9 |
| 56 | ally_1_last_action_10 | last_action_state | one-hot previous action of ally 1: action 10 |
| 57 | ally_2_last_action_0 | last_action_state | one-hot previous action of ally 2: action 0 |
| 58 | ally_2_last_action_1 | last_action_state | one-hot previous action of ally 2: action 1 |
| 59 | ally_2_last_action_2 | last_action_state | one-hot previous action of ally 2: action 2 |
| 60 | ally_2_last_action_3 | last_action_state | one-hot previous action of ally 2: action 3 |
| 61 | ally_2_last_action_4 | last_action_state | one-hot previous action of ally 2: action 4 |
| 62 | ally_2_last_action_5 | last_action_state | one-hot previous action of ally 2: action 5 |
| 63 | ally_2_last_action_6 | last_action_state | one-hot previous action of ally 2: action 6 |
| 64 | ally_2_last_action_7 | last_action_state | one-hot previous action of ally 2: action 7 |
| 65 | ally_2_last_action_8 | last_action_state | one-hot previous action of ally 2: action 8 |
| 66 | ally_2_last_action_9 | last_action_state | one-hot previous action of ally 2: action 9 |
| 67 | ally_2_last_action_10 | last_action_state | one-hot previous action of ally 2: action 10 |
| 68 | ally_3_last_action_0 | last_action_state | one-hot previous action of ally 3: action 0 |
| 69 | ally_3_last_action_1 | last_action_state | one-hot previous action of ally 3: action 1 |
| 70 | ally_3_last_action_2 | last_action_state | one-hot previous action of ally 3: action 2 |
| 71 | ally_3_last_action_3 | last_action_state | one-hot previous action of ally 3: action 3 |
| 72 | ally_3_last_action_4 | last_action_state | one-hot previous action of ally 3: action 4 |
| 73 | ally_3_last_action_5 | last_action_state | one-hot previous action of ally 3: action 5 |
| 74 | ally_3_last_action_6 | last_action_state | one-hot previous action of ally 3: action 6 |
| 75 | ally_3_last_action_7 | last_action_state | one-hot previous action of ally 3: action 7 |
| 76 | ally_3_last_action_8 | last_action_state | one-hot previous action of ally 3: action 8 |
| 77 | ally_3_last_action_9 | last_action_state | one-hot previous action of ally 3: action 9 |
| 78 | ally_3_last_action_10 | last_action_state | one-hot previous action of ally 3: action 10 |
| 79 | ally_4_last_action_0 | last_action_state | one-hot previous action of ally 4: action 0 |
| 80 | ally_4_last_action_1 | last_action_state | one-hot previous action of ally 4: action 1 |
| 81 | ally_4_last_action_2 | last_action_state | one-hot previous action of ally 4: action 2 |
| 82 | ally_4_last_action_3 | last_action_state | one-hot previous action of ally 4: action 3 |
| 83 | ally_4_last_action_4 | last_action_state | one-hot previous action of ally 4: action 4 |
| 84 | ally_4_last_action_5 | last_action_state | one-hot previous action of ally 4: action 5 |
| 85 | ally_4_last_action_6 | last_action_state | one-hot previous action of ally 4: action 6 |
| 86 | ally_4_last_action_7 | last_action_state | one-hot previous action of ally 4: action 7 |
| 87 | ally_4_last_action_8 | last_action_state | one-hot previous action of ally 4: action 8 |
| 88 | ally_4_last_action_9 | last_action_state | one-hot previous action of ally 4: action 9 |
| 89 | ally_4_last_action_10 | last_action_state | one-hot previous action of ally 4: action 10 |

## 5m_vs_6m

5 allied Marines vs 6 enemy Marines

Shape source: `5m_vs_6m/expert/qmix_2022-04-01_20-05-08/part_0.h5`

### Action Dimensions

| action_id | name | meaning |
| --- | --- | --- |
| 0 | no-op | no-op; usually only available for dead units |
| 1 | stop | stop |
| 2 | move_north | move_north |
| 3 | move_south | move_south |
| 4 | move_east | move_east |
| 5 | move_west | move_west |
| 6 | attack_enemy_0 | attack enemy unit 0 |
| 7 | attack_enemy_1 | attack enemy unit 1 |
| 8 | attack_enemy_2 | attack enemy unit 2 |
| 9 | attack_enemy_3 | attack enemy unit 3 |
| 10 | attack_enemy_4 | attack enemy unit 4 |
| 11 | attack_enemy_5 | attack enemy unit 5 |

### Observation Ranges

| component | range | dim | per_entity_dim |
| --- | --- | --- | --- |
| move_feats | [0, 4] | 4 |  |
| enemy_feats | [4, 34] | 30 | 5 |
| ally_feats | [34, 54] | 20 | 5 |
| own_feats | [54, 55] | 1 |  |

Observation feature names by index:

| index | name | group | meaning |
| --- | --- | --- | --- |
| 0 | move_north | move_feats | whether this movement direction is currently available for this observing agent |
| 1 | move_south | move_feats | whether this movement direction is currently available for this observing agent |
| 2 | move_east | move_feats | whether this movement direction is currently available for this observing agent |
| 3 | move_west | move_feats | whether this movement direction is currently available for this observing agent |
| 4 | enemy_0_available | enemy_feats | whether the corresponding attack action is currently available for this agent, i.e. the enemy is alive and in shooting range |
| 5 | enemy_0_distance | enemy_feats | normalized distance from this agent to the enemy |
| 6 | enemy_0_rel_x | enemy_feats | enemy x position relative to this agent, normalized by sight range |
| 7 | enemy_0_rel_y | enemy_feats | enemy y position relative to this agent, normalized by sight range |
| 8 | enemy_0_health | enemy_feats | enemy health fraction |
| 9 | enemy_1_available | enemy_feats | whether the corresponding attack action is currently available for this agent, i.e. the enemy is alive and in shooting range |
| 10 | enemy_1_distance | enemy_feats | normalized distance from this agent to the enemy |
| 11 | enemy_1_rel_x | enemy_feats | enemy x position relative to this agent, normalized by sight range |
| 12 | enemy_1_rel_y | enemy_feats | enemy y position relative to this agent, normalized by sight range |
| 13 | enemy_1_health | enemy_feats | enemy health fraction |
| 14 | enemy_2_available | enemy_feats | whether the corresponding attack action is currently available for this agent, i.e. the enemy is alive and in shooting range |
| 15 | enemy_2_distance | enemy_feats | normalized distance from this agent to the enemy |
| 16 | enemy_2_rel_x | enemy_feats | enemy x position relative to this agent, normalized by sight range |
| 17 | enemy_2_rel_y | enemy_feats | enemy y position relative to this agent, normalized by sight range |
| 18 | enemy_2_health | enemy_feats | enemy health fraction |
| 19 | enemy_3_available | enemy_feats | whether the corresponding attack action is currently available for this agent, i.e. the enemy is alive and in shooting range |
| 20 | enemy_3_distance | enemy_feats | normalized distance from this agent to the enemy |
| 21 | enemy_3_rel_x | enemy_feats | enemy x position relative to this agent, normalized by sight range |
| 22 | enemy_3_rel_y | enemy_feats | enemy y position relative to this agent, normalized by sight range |
| 23 | enemy_3_health | enemy_feats | enemy health fraction |
| 24 | enemy_4_available | enemy_feats | whether the corresponding attack action is currently available for this agent, i.e. the enemy is alive and in shooting range |
| 25 | enemy_4_distance | enemy_feats | normalized distance from this agent to the enemy |
| 26 | enemy_4_rel_x | enemy_feats | enemy x position relative to this agent, normalized by sight range |
| 27 | enemy_4_rel_y | enemy_feats | enemy y position relative to this agent, normalized by sight range |
| 28 | enemy_4_health | enemy_feats | enemy health fraction |
| 29 | enemy_5_available | enemy_feats | whether the corresponding attack action is currently available for this agent, i.e. the enemy is alive and in shooting range |
| 30 | enemy_5_distance | enemy_feats | normalized distance from this agent to the enemy |
| 31 | enemy_5_rel_x | enemy_feats | enemy x position relative to this agent, normalized by sight range |
| 32 | enemy_5_rel_y | enemy_feats | enemy y position relative to this agent, normalized by sight range |
| 33 | enemy_5_health | enemy_feats | enemy health fraction |
| 34 | ally_slot_0_visible | ally_feats | whether this other allied unit is visible to the observing agent |
| 35 | ally_slot_0_distance | ally_feats | normalized distance from this agent to the ally |
| 36 | ally_slot_0_rel_x | ally_feats | ally x position relative to this agent, normalized by sight range |
| 37 | ally_slot_0_rel_y | ally_feats | ally y position relative to this agent, normalized by sight range |
| 38 | ally_slot_0_health | ally_feats | ally health fraction |
| 39 | ally_slot_1_visible | ally_feats | whether this other allied unit is visible to the observing agent |
| 40 | ally_slot_1_distance | ally_feats | normalized distance from this agent to the ally |
| 41 | ally_slot_1_rel_x | ally_feats | ally x position relative to this agent, normalized by sight range |
| 42 | ally_slot_1_rel_y | ally_feats | ally y position relative to this agent, normalized by sight range |
| 43 | ally_slot_1_health | ally_feats | ally health fraction |
| 44 | ally_slot_2_visible | ally_feats | whether this other allied unit is visible to the observing agent |
| 45 | ally_slot_2_distance | ally_feats | normalized distance from this agent to the ally |
| 46 | ally_slot_2_rel_x | ally_feats | ally x position relative to this agent, normalized by sight range |
| 47 | ally_slot_2_rel_y | ally_feats | ally y position relative to this agent, normalized by sight range |
| 48 | ally_slot_2_health | ally_feats | ally health fraction |
| 49 | ally_slot_3_visible | ally_feats | whether this other allied unit is visible to the observing agent |
| 50 | ally_slot_3_distance | ally_feats | normalized distance from this agent to the ally |
| 51 | ally_slot_3_rel_x | ally_feats | ally x position relative to this agent, normalized by sight range |
| 52 | ally_slot_3_rel_y | ally_feats | ally y position relative to this agent, normalized by sight range |
| 53 | ally_slot_3_health | ally_feats | ally health fraction |
| 54 | own_health | own_feats | this agent's health fraction |

### State Ranges

| component | range | dim | per_entity_dim |
| --- | --- | --- | --- |
| ally_state | [0, 20] | 20 | 4 |
| enemy_state | [20, 38] | 18 | 3 |
| last_action_state | [38, 98] | 60 | 12 |

State feature names by index:

| index | name | group | meaning |
| --- | --- | --- | --- |
| 0 | ally_0_health | ally_state | ally health fraction |
| 1 | ally_0_weapon_cooldown | ally_state | ally weapon cooldown / energy-like combat feature |
| 2 | ally_0_rel_x | ally_state | ally x position relative to map center, normalized by max map x distance |
| 3 | ally_0_rel_y | ally_state | ally y position relative to map center, normalized by max map y distance |
| 4 | ally_1_health | ally_state | ally health fraction |
| 5 | ally_1_weapon_cooldown | ally_state | ally weapon cooldown / energy-like combat feature |
| 6 | ally_1_rel_x | ally_state | ally x position relative to map center, normalized by max map x distance |
| 7 | ally_1_rel_y | ally_state | ally y position relative to map center, normalized by max map y distance |
| 8 | ally_2_health | ally_state | ally health fraction |
| 9 | ally_2_weapon_cooldown | ally_state | ally weapon cooldown / energy-like combat feature |
| 10 | ally_2_rel_x | ally_state | ally x position relative to map center, normalized by max map x distance |
| 11 | ally_2_rel_y | ally_state | ally y position relative to map center, normalized by max map y distance |
| 12 | ally_3_health | ally_state | ally health fraction |
| 13 | ally_3_weapon_cooldown | ally_state | ally weapon cooldown / energy-like combat feature |
| 14 | ally_3_rel_x | ally_state | ally x position relative to map center, normalized by max map x distance |
| 15 | ally_3_rel_y | ally_state | ally y position relative to map center, normalized by max map y distance |
| 16 | ally_4_health | ally_state | ally health fraction |
| 17 | ally_4_weapon_cooldown | ally_state | ally weapon cooldown / energy-like combat feature |
| 18 | ally_4_rel_x | ally_state | ally x position relative to map center, normalized by max map x distance |
| 19 | ally_4_rel_y | ally_state | ally y position relative to map center, normalized by max map y distance |
| 20 | enemy_0_health | enemy_state | enemy health fraction |
| 21 | enemy_0_rel_x | enemy_state | enemy x position relative to map center, normalized by max map x distance |
| 22 | enemy_0_rel_y | enemy_state | enemy y position relative to map center, normalized by max map y distance |
| 23 | enemy_1_health | enemy_state | enemy health fraction |
| 24 | enemy_1_rel_x | enemy_state | enemy x position relative to map center, normalized by max map x distance |
| 25 | enemy_1_rel_y | enemy_state | enemy y position relative to map center, normalized by max map y distance |
| 26 | enemy_2_health | enemy_state | enemy health fraction |
| 27 | enemy_2_rel_x | enemy_state | enemy x position relative to map center, normalized by max map x distance |
| 28 | enemy_2_rel_y | enemy_state | enemy y position relative to map center, normalized by max map y distance |
| 29 | enemy_3_health | enemy_state | enemy health fraction |
| 30 | enemy_3_rel_x | enemy_state | enemy x position relative to map center, normalized by max map x distance |
| 31 | enemy_3_rel_y | enemy_state | enemy y position relative to map center, normalized by max map y distance |
| 32 | enemy_4_health | enemy_state | enemy health fraction |
| 33 | enemy_4_rel_x | enemy_state | enemy x position relative to map center, normalized by max map x distance |
| 34 | enemy_4_rel_y | enemy_state | enemy y position relative to map center, normalized by max map y distance |
| 35 | enemy_5_health | enemy_state | enemy health fraction |
| 36 | enemy_5_rel_x | enemy_state | enemy x position relative to map center, normalized by max map x distance |
| 37 | enemy_5_rel_y | enemy_state | enemy y position relative to map center, normalized by max map y distance |
| 38 | ally_0_last_action_0 | last_action_state | one-hot previous action of ally 0: action 0 |
| 39 | ally_0_last_action_1 | last_action_state | one-hot previous action of ally 0: action 1 |
| 40 | ally_0_last_action_2 | last_action_state | one-hot previous action of ally 0: action 2 |
| 41 | ally_0_last_action_3 | last_action_state | one-hot previous action of ally 0: action 3 |
| 42 | ally_0_last_action_4 | last_action_state | one-hot previous action of ally 0: action 4 |
| 43 | ally_0_last_action_5 | last_action_state | one-hot previous action of ally 0: action 5 |
| 44 | ally_0_last_action_6 | last_action_state | one-hot previous action of ally 0: action 6 |
| 45 | ally_0_last_action_7 | last_action_state | one-hot previous action of ally 0: action 7 |
| 46 | ally_0_last_action_8 | last_action_state | one-hot previous action of ally 0: action 8 |
| 47 | ally_0_last_action_9 | last_action_state | one-hot previous action of ally 0: action 9 |
| 48 | ally_0_last_action_10 | last_action_state | one-hot previous action of ally 0: action 10 |
| 49 | ally_0_last_action_11 | last_action_state | one-hot previous action of ally 0: action 11 |
| 50 | ally_1_last_action_0 | last_action_state | one-hot previous action of ally 1: action 0 |
| 51 | ally_1_last_action_1 | last_action_state | one-hot previous action of ally 1: action 1 |
| 52 | ally_1_last_action_2 | last_action_state | one-hot previous action of ally 1: action 2 |
| 53 | ally_1_last_action_3 | last_action_state | one-hot previous action of ally 1: action 3 |
| 54 | ally_1_last_action_4 | last_action_state | one-hot previous action of ally 1: action 4 |
| 55 | ally_1_last_action_5 | last_action_state | one-hot previous action of ally 1: action 5 |
| 56 | ally_1_last_action_6 | last_action_state | one-hot previous action of ally 1: action 6 |
| 57 | ally_1_last_action_7 | last_action_state | one-hot previous action of ally 1: action 7 |
| 58 | ally_1_last_action_8 | last_action_state | one-hot previous action of ally 1: action 8 |
| 59 | ally_1_last_action_9 | last_action_state | one-hot previous action of ally 1: action 9 |
| 60 | ally_1_last_action_10 | last_action_state | one-hot previous action of ally 1: action 10 |
| 61 | ally_1_last_action_11 | last_action_state | one-hot previous action of ally 1: action 11 |
| 62 | ally_2_last_action_0 | last_action_state | one-hot previous action of ally 2: action 0 |
| 63 | ally_2_last_action_1 | last_action_state | one-hot previous action of ally 2: action 1 |
| 64 | ally_2_last_action_2 | last_action_state | one-hot previous action of ally 2: action 2 |
| 65 | ally_2_last_action_3 | last_action_state | one-hot previous action of ally 2: action 3 |
| 66 | ally_2_last_action_4 | last_action_state | one-hot previous action of ally 2: action 4 |
| 67 | ally_2_last_action_5 | last_action_state | one-hot previous action of ally 2: action 5 |
| 68 | ally_2_last_action_6 | last_action_state | one-hot previous action of ally 2: action 6 |
| 69 | ally_2_last_action_7 | last_action_state | one-hot previous action of ally 2: action 7 |
| 70 | ally_2_last_action_8 | last_action_state | one-hot previous action of ally 2: action 8 |
| 71 | ally_2_last_action_9 | last_action_state | one-hot previous action of ally 2: action 9 |
| 72 | ally_2_last_action_10 | last_action_state | one-hot previous action of ally 2: action 10 |
| 73 | ally_2_last_action_11 | last_action_state | one-hot previous action of ally 2: action 11 |
| 74 | ally_3_last_action_0 | last_action_state | one-hot previous action of ally 3: action 0 |
| 75 | ally_3_last_action_1 | last_action_state | one-hot previous action of ally 3: action 1 |
| 76 | ally_3_last_action_2 | last_action_state | one-hot previous action of ally 3: action 2 |
| 77 | ally_3_last_action_3 | last_action_state | one-hot previous action of ally 3: action 3 |
| 78 | ally_3_last_action_4 | last_action_state | one-hot previous action of ally 3: action 4 |
| 79 | ally_3_last_action_5 | last_action_state | one-hot previous action of ally 3: action 5 |
| 80 | ally_3_last_action_6 | last_action_state | one-hot previous action of ally 3: action 6 |
| 81 | ally_3_last_action_7 | last_action_state | one-hot previous action of ally 3: action 7 |
| 82 | ally_3_last_action_8 | last_action_state | one-hot previous action of ally 3: action 8 |
| 83 | ally_3_last_action_9 | last_action_state | one-hot previous action of ally 3: action 9 |
| 84 | ally_3_last_action_10 | last_action_state | one-hot previous action of ally 3: action 10 |
| 85 | ally_3_last_action_11 | last_action_state | one-hot previous action of ally 3: action 11 |
| 86 | ally_4_last_action_0 | last_action_state | one-hot previous action of ally 4: action 0 |
| 87 | ally_4_last_action_1 | last_action_state | one-hot previous action of ally 4: action 1 |
| 88 | ally_4_last_action_2 | last_action_state | one-hot previous action of ally 4: action 2 |
| 89 | ally_4_last_action_3 | last_action_state | one-hot previous action of ally 4: action 3 |
| 90 | ally_4_last_action_4 | last_action_state | one-hot previous action of ally 4: action 4 |
| 91 | ally_4_last_action_5 | last_action_state | one-hot previous action of ally 4: action 5 |
| 92 | ally_4_last_action_6 | last_action_state | one-hot previous action of ally 4: action 6 |
| 93 | ally_4_last_action_7 | last_action_state | one-hot previous action of ally 4: action 7 |
| 94 | ally_4_last_action_8 | last_action_state | one-hot previous action of ally 4: action 8 |
| 95 | ally_4_last_action_9 | last_action_state | one-hot previous action of ally 4: action 9 |
| 96 | ally_4_last_action_10 | last_action_state | one-hot previous action of ally 4: action 10 |
| 97 | ally_4_last_action_11 | last_action_state | one-hot previous action of ally 4: action 11 |

## 8m

8 allied Marines vs 8 enemy Marines

Shape source: `8m/expert/qmix_2022-04-01_20-04-54/part_0.h5`

### Action Dimensions

| action_id | name | meaning |
| --- | --- | --- |
| 0 | no-op | no-op; usually only available for dead units |
| 1 | stop | stop |
| 2 | move_north | move_north |
| 3 | move_south | move_south |
| 4 | move_east | move_east |
| 5 | move_west | move_west |
| 6 | attack_enemy_0 | attack enemy unit 0 |
| 7 | attack_enemy_1 | attack enemy unit 1 |
| 8 | attack_enemy_2 | attack enemy unit 2 |
| 9 | attack_enemy_3 | attack enemy unit 3 |
| 10 | attack_enemy_4 | attack enemy unit 4 |
| 11 | attack_enemy_5 | attack enemy unit 5 |
| 12 | attack_enemy_6 | attack enemy unit 6 |
| 13 | attack_enemy_7 | attack enemy unit 7 |

### Observation Ranges

| component | range | dim | per_entity_dim |
| --- | --- | --- | --- |
| move_feats | [0, 4] | 4 |  |
| enemy_feats | [4, 44] | 40 | 5 |
| ally_feats | [44, 79] | 35 | 5 |
| own_feats | [79, 80] | 1 |  |

Observation feature names by index:

| index | name | group | meaning |
| --- | --- | --- | --- |
| 0 | move_north | move_feats | whether this movement direction is currently available for this observing agent |
| 1 | move_south | move_feats | whether this movement direction is currently available for this observing agent |
| 2 | move_east | move_feats | whether this movement direction is currently available for this observing agent |
| 3 | move_west | move_feats | whether this movement direction is currently available for this observing agent |
| 4 | enemy_0_available | enemy_feats | whether the corresponding attack action is currently available for this agent, i.e. the enemy is alive and in shooting range |
| 5 | enemy_0_distance | enemy_feats | normalized distance from this agent to the enemy |
| 6 | enemy_0_rel_x | enemy_feats | enemy x position relative to this agent, normalized by sight range |
| 7 | enemy_0_rel_y | enemy_feats | enemy y position relative to this agent, normalized by sight range |
| 8 | enemy_0_health | enemy_feats | enemy health fraction |
| 9 | enemy_1_available | enemy_feats | whether the corresponding attack action is currently available for this agent, i.e. the enemy is alive and in shooting range |
| 10 | enemy_1_distance | enemy_feats | normalized distance from this agent to the enemy |
| 11 | enemy_1_rel_x | enemy_feats | enemy x position relative to this agent, normalized by sight range |
| 12 | enemy_1_rel_y | enemy_feats | enemy y position relative to this agent, normalized by sight range |
| 13 | enemy_1_health | enemy_feats | enemy health fraction |
| 14 | enemy_2_available | enemy_feats | whether the corresponding attack action is currently available for this agent, i.e. the enemy is alive and in shooting range |
| 15 | enemy_2_distance | enemy_feats | normalized distance from this agent to the enemy |
| 16 | enemy_2_rel_x | enemy_feats | enemy x position relative to this agent, normalized by sight range |
| 17 | enemy_2_rel_y | enemy_feats | enemy y position relative to this agent, normalized by sight range |
| 18 | enemy_2_health | enemy_feats | enemy health fraction |
| 19 | enemy_3_available | enemy_feats | whether the corresponding attack action is currently available for this agent, i.e. the enemy is alive and in shooting range |
| 20 | enemy_3_distance | enemy_feats | normalized distance from this agent to the enemy |
| 21 | enemy_3_rel_x | enemy_feats | enemy x position relative to this agent, normalized by sight range |
| 22 | enemy_3_rel_y | enemy_feats | enemy y position relative to this agent, normalized by sight range |
| 23 | enemy_3_health | enemy_feats | enemy health fraction |
| 24 | enemy_4_available | enemy_feats | whether the corresponding attack action is currently available for this agent, i.e. the enemy is alive and in shooting range |
| 25 | enemy_4_distance | enemy_feats | normalized distance from this agent to the enemy |
| 26 | enemy_4_rel_x | enemy_feats | enemy x position relative to this agent, normalized by sight range |
| 27 | enemy_4_rel_y | enemy_feats | enemy y position relative to this agent, normalized by sight range |
| 28 | enemy_4_health | enemy_feats | enemy health fraction |
| 29 | enemy_5_available | enemy_feats | whether the corresponding attack action is currently available for this agent, i.e. the enemy is alive and in shooting range |
| 30 | enemy_5_distance | enemy_feats | normalized distance from this agent to the enemy |
| 31 | enemy_5_rel_x | enemy_feats | enemy x position relative to this agent, normalized by sight range |
| 32 | enemy_5_rel_y | enemy_feats | enemy y position relative to this agent, normalized by sight range |
| 33 | enemy_5_health | enemy_feats | enemy health fraction |
| 34 | enemy_6_available | enemy_feats | whether the corresponding attack action is currently available for this agent, i.e. the enemy is alive and in shooting range |
| 35 | enemy_6_distance | enemy_feats | normalized distance from this agent to the enemy |
| 36 | enemy_6_rel_x | enemy_feats | enemy x position relative to this agent, normalized by sight range |
| 37 | enemy_6_rel_y | enemy_feats | enemy y position relative to this agent, normalized by sight range |
| 38 | enemy_6_health | enemy_feats | enemy health fraction |
| 39 | enemy_7_available | enemy_feats | whether the corresponding attack action is currently available for this agent, i.e. the enemy is alive and in shooting range |
| 40 | enemy_7_distance | enemy_feats | normalized distance from this agent to the enemy |
| 41 | enemy_7_rel_x | enemy_feats | enemy x position relative to this agent, normalized by sight range |
| 42 | enemy_7_rel_y | enemy_feats | enemy y position relative to this agent, normalized by sight range |
| 43 | enemy_7_health | enemy_feats | enemy health fraction |
| 44 | ally_slot_0_visible | ally_feats | whether this other allied unit is visible to the observing agent |
| 45 | ally_slot_0_distance | ally_feats | normalized distance from this agent to the ally |
| 46 | ally_slot_0_rel_x | ally_feats | ally x position relative to this agent, normalized by sight range |
| 47 | ally_slot_0_rel_y | ally_feats | ally y position relative to this agent, normalized by sight range |
| 48 | ally_slot_0_health | ally_feats | ally health fraction |
| 49 | ally_slot_1_visible | ally_feats | whether this other allied unit is visible to the observing agent |
| 50 | ally_slot_1_distance | ally_feats | normalized distance from this agent to the ally |
| 51 | ally_slot_1_rel_x | ally_feats | ally x position relative to this agent, normalized by sight range |
| 52 | ally_slot_1_rel_y | ally_feats | ally y position relative to this agent, normalized by sight range |
| 53 | ally_slot_1_health | ally_feats | ally health fraction |
| 54 | ally_slot_2_visible | ally_feats | whether this other allied unit is visible to the observing agent |
| 55 | ally_slot_2_distance | ally_feats | normalized distance from this agent to the ally |
| 56 | ally_slot_2_rel_x | ally_feats | ally x position relative to this agent, normalized by sight range |
| 57 | ally_slot_2_rel_y | ally_feats | ally y position relative to this agent, normalized by sight range |
| 58 | ally_slot_2_health | ally_feats | ally health fraction |
| 59 | ally_slot_3_visible | ally_feats | whether this other allied unit is visible to the observing agent |
| 60 | ally_slot_3_distance | ally_feats | normalized distance from this agent to the ally |
| 61 | ally_slot_3_rel_x | ally_feats | ally x position relative to this agent, normalized by sight range |
| 62 | ally_slot_3_rel_y | ally_feats | ally y position relative to this agent, normalized by sight range |
| 63 | ally_slot_3_health | ally_feats | ally health fraction |
| 64 | ally_slot_4_visible | ally_feats | whether this other allied unit is visible to the observing agent |
| 65 | ally_slot_4_distance | ally_feats | normalized distance from this agent to the ally |
| 66 | ally_slot_4_rel_x | ally_feats | ally x position relative to this agent, normalized by sight range |
| 67 | ally_slot_4_rel_y | ally_feats | ally y position relative to this agent, normalized by sight range |
| 68 | ally_slot_4_health | ally_feats | ally health fraction |
| 69 | ally_slot_5_visible | ally_feats | whether this other allied unit is visible to the observing agent |
| 70 | ally_slot_5_distance | ally_feats | normalized distance from this agent to the ally |
| 71 | ally_slot_5_rel_x | ally_feats | ally x position relative to this agent, normalized by sight range |
| 72 | ally_slot_5_rel_y | ally_feats | ally y position relative to this agent, normalized by sight range |
| 73 | ally_slot_5_health | ally_feats | ally health fraction |
| 74 | ally_slot_6_visible | ally_feats | whether this other allied unit is visible to the observing agent |
| 75 | ally_slot_6_distance | ally_feats | normalized distance from this agent to the ally |
| 76 | ally_slot_6_rel_x | ally_feats | ally x position relative to this agent, normalized by sight range |
| 77 | ally_slot_6_rel_y | ally_feats | ally y position relative to this agent, normalized by sight range |
| 78 | ally_slot_6_health | ally_feats | ally health fraction |
| 79 | own_health | own_feats | this agent's health fraction |

### State Ranges

| component | range | dim | per_entity_dim |
| --- | --- | --- | --- |
| ally_state | [0, 32] | 32 | 4 |
| enemy_state | [32, 56] | 24 | 3 |
| last_action_state | [56, 168] | 112 | 14 |

State feature names by index:

| index | name | group | meaning |
| --- | --- | --- | --- |
| 0 | ally_0_health | ally_state | ally health fraction |
| 1 | ally_0_weapon_cooldown | ally_state | ally weapon cooldown / energy-like combat feature |
| 2 | ally_0_rel_x | ally_state | ally x position relative to map center, normalized by max map x distance |
| 3 | ally_0_rel_y | ally_state | ally y position relative to map center, normalized by max map y distance |
| 4 | ally_1_health | ally_state | ally health fraction |
| 5 | ally_1_weapon_cooldown | ally_state | ally weapon cooldown / energy-like combat feature |
| 6 | ally_1_rel_x | ally_state | ally x position relative to map center, normalized by max map x distance |
| 7 | ally_1_rel_y | ally_state | ally y position relative to map center, normalized by max map y distance |
| 8 | ally_2_health | ally_state | ally health fraction |
| 9 | ally_2_weapon_cooldown | ally_state | ally weapon cooldown / energy-like combat feature |
| 10 | ally_2_rel_x | ally_state | ally x position relative to map center, normalized by max map x distance |
| 11 | ally_2_rel_y | ally_state | ally y position relative to map center, normalized by max map y distance |
| 12 | ally_3_health | ally_state | ally health fraction |
| 13 | ally_3_weapon_cooldown | ally_state | ally weapon cooldown / energy-like combat feature |
| 14 | ally_3_rel_x | ally_state | ally x position relative to map center, normalized by max map x distance |
| 15 | ally_3_rel_y | ally_state | ally y position relative to map center, normalized by max map y distance |
| 16 | ally_4_health | ally_state | ally health fraction |
| 17 | ally_4_weapon_cooldown | ally_state | ally weapon cooldown / energy-like combat feature |
| 18 | ally_4_rel_x | ally_state | ally x position relative to map center, normalized by max map x distance |
| 19 | ally_4_rel_y | ally_state | ally y position relative to map center, normalized by max map y distance |
| 20 | ally_5_health | ally_state | ally health fraction |
| 21 | ally_5_weapon_cooldown | ally_state | ally weapon cooldown / energy-like combat feature |
| 22 | ally_5_rel_x | ally_state | ally x position relative to map center, normalized by max map x distance |
| 23 | ally_5_rel_y | ally_state | ally y position relative to map center, normalized by max map y distance |
| 24 | ally_6_health | ally_state | ally health fraction |
| 25 | ally_6_weapon_cooldown | ally_state | ally weapon cooldown / energy-like combat feature |
| 26 | ally_6_rel_x | ally_state | ally x position relative to map center, normalized by max map x distance |
| 27 | ally_6_rel_y | ally_state | ally y position relative to map center, normalized by max map y distance |
| 28 | ally_7_health | ally_state | ally health fraction |
| 29 | ally_7_weapon_cooldown | ally_state | ally weapon cooldown / energy-like combat feature |
| 30 | ally_7_rel_x | ally_state | ally x position relative to map center, normalized by max map x distance |
| 31 | ally_7_rel_y | ally_state | ally y position relative to map center, normalized by max map y distance |
| 32 | enemy_0_health | enemy_state | enemy health fraction |
| 33 | enemy_0_rel_x | enemy_state | enemy x position relative to map center, normalized by max map x distance |
| 34 | enemy_0_rel_y | enemy_state | enemy y position relative to map center, normalized by max map y distance |
| 35 | enemy_1_health | enemy_state | enemy health fraction |
| 36 | enemy_1_rel_x | enemy_state | enemy x position relative to map center, normalized by max map x distance |
| 37 | enemy_1_rel_y | enemy_state | enemy y position relative to map center, normalized by max map y distance |
| 38 | enemy_2_health | enemy_state | enemy health fraction |
| 39 | enemy_2_rel_x | enemy_state | enemy x position relative to map center, normalized by max map x distance |
| 40 | enemy_2_rel_y | enemy_state | enemy y position relative to map center, normalized by max map y distance |
| 41 | enemy_3_health | enemy_state | enemy health fraction |
| 42 | enemy_3_rel_x | enemy_state | enemy x position relative to map center, normalized by max map x distance |
| 43 | enemy_3_rel_y | enemy_state | enemy y position relative to map center, normalized by max map y distance |
| 44 | enemy_4_health | enemy_state | enemy health fraction |
| 45 | enemy_4_rel_x | enemy_state | enemy x position relative to map center, normalized by max map x distance |
| 46 | enemy_4_rel_y | enemy_state | enemy y position relative to map center, normalized by max map y distance |
| 47 | enemy_5_health | enemy_state | enemy health fraction |
| 48 | enemy_5_rel_x | enemy_state | enemy x position relative to map center, normalized by max map x distance |
| 49 | enemy_5_rel_y | enemy_state | enemy y position relative to map center, normalized by max map y distance |
| 50 | enemy_6_health | enemy_state | enemy health fraction |
| 51 | enemy_6_rel_x | enemy_state | enemy x position relative to map center, normalized by max map x distance |
| 52 | enemy_6_rel_y | enemy_state | enemy y position relative to map center, normalized by max map y distance |
| 53 | enemy_7_health | enemy_state | enemy health fraction |
| 54 | enemy_7_rel_x | enemy_state | enemy x position relative to map center, normalized by max map x distance |
| 55 | enemy_7_rel_y | enemy_state | enemy y position relative to map center, normalized by max map y distance |
| 56 | ally_0_last_action_0 | last_action_state | one-hot previous action of ally 0: action 0 |
| 57 | ally_0_last_action_1 | last_action_state | one-hot previous action of ally 0: action 1 |
| 58 | ally_0_last_action_2 | last_action_state | one-hot previous action of ally 0: action 2 |
| 59 | ally_0_last_action_3 | last_action_state | one-hot previous action of ally 0: action 3 |
| 60 | ally_0_last_action_4 | last_action_state | one-hot previous action of ally 0: action 4 |
| 61 | ally_0_last_action_5 | last_action_state | one-hot previous action of ally 0: action 5 |
| 62 | ally_0_last_action_6 | last_action_state | one-hot previous action of ally 0: action 6 |
| 63 | ally_0_last_action_7 | last_action_state | one-hot previous action of ally 0: action 7 |
| 64 | ally_0_last_action_8 | last_action_state | one-hot previous action of ally 0: action 8 |
| 65 | ally_0_last_action_9 | last_action_state | one-hot previous action of ally 0: action 9 |
| 66 | ally_0_last_action_10 | last_action_state | one-hot previous action of ally 0: action 10 |
| 67 | ally_0_last_action_11 | last_action_state | one-hot previous action of ally 0: action 11 |
| 68 | ally_0_last_action_12 | last_action_state | one-hot previous action of ally 0: action 12 |
| 69 | ally_0_last_action_13 | last_action_state | one-hot previous action of ally 0: action 13 |
| 70 | ally_1_last_action_0 | last_action_state | one-hot previous action of ally 1: action 0 |
| 71 | ally_1_last_action_1 | last_action_state | one-hot previous action of ally 1: action 1 |
| 72 | ally_1_last_action_2 | last_action_state | one-hot previous action of ally 1: action 2 |
| 73 | ally_1_last_action_3 | last_action_state | one-hot previous action of ally 1: action 3 |
| 74 | ally_1_last_action_4 | last_action_state | one-hot previous action of ally 1: action 4 |
| 75 | ally_1_last_action_5 | last_action_state | one-hot previous action of ally 1: action 5 |
| 76 | ally_1_last_action_6 | last_action_state | one-hot previous action of ally 1: action 6 |
| 77 | ally_1_last_action_7 | last_action_state | one-hot previous action of ally 1: action 7 |
| 78 | ally_1_last_action_8 | last_action_state | one-hot previous action of ally 1: action 8 |
| 79 | ally_1_last_action_9 | last_action_state | one-hot previous action of ally 1: action 9 |
| 80 | ally_1_last_action_10 | last_action_state | one-hot previous action of ally 1: action 10 |
| 81 | ally_1_last_action_11 | last_action_state | one-hot previous action of ally 1: action 11 |
| 82 | ally_1_last_action_12 | last_action_state | one-hot previous action of ally 1: action 12 |
| 83 | ally_1_last_action_13 | last_action_state | one-hot previous action of ally 1: action 13 |
| 84 | ally_2_last_action_0 | last_action_state | one-hot previous action of ally 2: action 0 |
| 85 | ally_2_last_action_1 | last_action_state | one-hot previous action of ally 2: action 1 |
| 86 | ally_2_last_action_2 | last_action_state | one-hot previous action of ally 2: action 2 |
| 87 | ally_2_last_action_3 | last_action_state | one-hot previous action of ally 2: action 3 |
| 88 | ally_2_last_action_4 | last_action_state | one-hot previous action of ally 2: action 4 |
| 89 | ally_2_last_action_5 | last_action_state | one-hot previous action of ally 2: action 5 |
| 90 | ally_2_last_action_6 | last_action_state | one-hot previous action of ally 2: action 6 |
| 91 | ally_2_last_action_7 | last_action_state | one-hot previous action of ally 2: action 7 |
| 92 | ally_2_last_action_8 | last_action_state | one-hot previous action of ally 2: action 8 |
| 93 | ally_2_last_action_9 | last_action_state | one-hot previous action of ally 2: action 9 |
| 94 | ally_2_last_action_10 | last_action_state | one-hot previous action of ally 2: action 10 |
| 95 | ally_2_last_action_11 | last_action_state | one-hot previous action of ally 2: action 11 |
| 96 | ally_2_last_action_12 | last_action_state | one-hot previous action of ally 2: action 12 |
| 97 | ally_2_last_action_13 | last_action_state | one-hot previous action of ally 2: action 13 |
| 98 | ally_3_last_action_0 | last_action_state | one-hot previous action of ally 3: action 0 |
| 99 | ally_3_last_action_1 | last_action_state | one-hot previous action of ally 3: action 1 |
| 100 | ally_3_last_action_2 | last_action_state | one-hot previous action of ally 3: action 2 |
| 101 | ally_3_last_action_3 | last_action_state | one-hot previous action of ally 3: action 3 |
| 102 | ally_3_last_action_4 | last_action_state | one-hot previous action of ally 3: action 4 |
| 103 | ally_3_last_action_5 | last_action_state | one-hot previous action of ally 3: action 5 |
| 104 | ally_3_last_action_6 | last_action_state | one-hot previous action of ally 3: action 6 |
| 105 | ally_3_last_action_7 | last_action_state | one-hot previous action of ally 3: action 7 |
| 106 | ally_3_last_action_8 | last_action_state | one-hot previous action of ally 3: action 8 |
| 107 | ally_3_last_action_9 | last_action_state | one-hot previous action of ally 3: action 9 |
| 108 | ally_3_last_action_10 | last_action_state | one-hot previous action of ally 3: action 10 |
| 109 | ally_3_last_action_11 | last_action_state | one-hot previous action of ally 3: action 11 |
| 110 | ally_3_last_action_12 | last_action_state | one-hot previous action of ally 3: action 12 |
| 111 | ally_3_last_action_13 | last_action_state | one-hot previous action of ally 3: action 13 |
| 112 | ally_4_last_action_0 | last_action_state | one-hot previous action of ally 4: action 0 |
| 113 | ally_4_last_action_1 | last_action_state | one-hot previous action of ally 4: action 1 |
| 114 | ally_4_last_action_2 | last_action_state | one-hot previous action of ally 4: action 2 |
| 115 | ally_4_last_action_3 | last_action_state | one-hot previous action of ally 4: action 3 |
| 116 | ally_4_last_action_4 | last_action_state | one-hot previous action of ally 4: action 4 |
| 117 | ally_4_last_action_5 | last_action_state | one-hot previous action of ally 4: action 5 |
| 118 | ally_4_last_action_6 | last_action_state | one-hot previous action of ally 4: action 6 |
| 119 | ally_4_last_action_7 | last_action_state | one-hot previous action of ally 4: action 7 |
| 120 | ally_4_last_action_8 | last_action_state | one-hot previous action of ally 4: action 8 |
| 121 | ally_4_last_action_9 | last_action_state | one-hot previous action of ally 4: action 9 |
| 122 | ally_4_last_action_10 | last_action_state | one-hot previous action of ally 4: action 10 |
| 123 | ally_4_last_action_11 | last_action_state | one-hot previous action of ally 4: action 11 |
| 124 | ally_4_last_action_12 | last_action_state | one-hot previous action of ally 4: action 12 |
| 125 | ally_4_last_action_13 | last_action_state | one-hot previous action of ally 4: action 13 |
| 126 | ally_5_last_action_0 | last_action_state | one-hot previous action of ally 5: action 0 |
| 127 | ally_5_last_action_1 | last_action_state | one-hot previous action of ally 5: action 1 |
| 128 | ally_5_last_action_2 | last_action_state | one-hot previous action of ally 5: action 2 |
| 129 | ally_5_last_action_3 | last_action_state | one-hot previous action of ally 5: action 3 |
| 130 | ally_5_last_action_4 | last_action_state | one-hot previous action of ally 5: action 4 |
| 131 | ally_5_last_action_5 | last_action_state | one-hot previous action of ally 5: action 5 |
| 132 | ally_5_last_action_6 | last_action_state | one-hot previous action of ally 5: action 6 |
| 133 | ally_5_last_action_7 | last_action_state | one-hot previous action of ally 5: action 7 |
| 134 | ally_5_last_action_8 | last_action_state | one-hot previous action of ally 5: action 8 |
| 135 | ally_5_last_action_9 | last_action_state | one-hot previous action of ally 5: action 9 |
| 136 | ally_5_last_action_10 | last_action_state | one-hot previous action of ally 5: action 10 |
| 137 | ally_5_last_action_11 | last_action_state | one-hot previous action of ally 5: action 11 |
| 138 | ally_5_last_action_12 | last_action_state | one-hot previous action of ally 5: action 12 |
| 139 | ally_5_last_action_13 | last_action_state | one-hot previous action of ally 5: action 13 |
| 140 | ally_6_last_action_0 | last_action_state | one-hot previous action of ally 6: action 0 |
| 141 | ally_6_last_action_1 | last_action_state | one-hot previous action of ally 6: action 1 |
| 142 | ally_6_last_action_2 | last_action_state | one-hot previous action of ally 6: action 2 |
| 143 | ally_6_last_action_3 | last_action_state | one-hot previous action of ally 6: action 3 |
| 144 | ally_6_last_action_4 | last_action_state | one-hot previous action of ally 6: action 4 |
| 145 | ally_6_last_action_5 | last_action_state | one-hot previous action of ally 6: action 5 |
| 146 | ally_6_last_action_6 | last_action_state | one-hot previous action of ally 6: action 6 |
| 147 | ally_6_last_action_7 | last_action_state | one-hot previous action of ally 6: action 7 |
| 148 | ally_6_last_action_8 | last_action_state | one-hot previous action of ally 6: action 8 |
| 149 | ally_6_last_action_9 | last_action_state | one-hot previous action of ally 6: action 9 |
| 150 | ally_6_last_action_10 | last_action_state | one-hot previous action of ally 6: action 10 |
| 151 | ally_6_last_action_11 | last_action_state | one-hot previous action of ally 6: action 11 |
| 152 | ally_6_last_action_12 | last_action_state | one-hot previous action of ally 6: action 12 |
| 153 | ally_6_last_action_13 | last_action_state | one-hot previous action of ally 6: action 13 |
| 154 | ally_7_last_action_0 | last_action_state | one-hot previous action of ally 7: action 0 |
| 155 | ally_7_last_action_1 | last_action_state | one-hot previous action of ally 7: action 1 |
| 156 | ally_7_last_action_2 | last_action_state | one-hot previous action of ally 7: action 2 |
| 157 | ally_7_last_action_3 | last_action_state | one-hot previous action of ally 7: action 3 |
| 158 | ally_7_last_action_4 | last_action_state | one-hot previous action of ally 7: action 4 |
| 159 | ally_7_last_action_5 | last_action_state | one-hot previous action of ally 7: action 5 |
| 160 | ally_7_last_action_6 | last_action_state | one-hot previous action of ally 7: action 6 |
| 161 | ally_7_last_action_7 | last_action_state | one-hot previous action of ally 7: action 7 |
| 162 | ally_7_last_action_8 | last_action_state | one-hot previous action of ally 7: action 8 |
| 163 | ally_7_last_action_9 | last_action_state | one-hot previous action of ally 7: action 9 |
| 164 | ally_7_last_action_10 | last_action_state | one-hot previous action of ally 7: action 10 |
| 165 | ally_7_last_action_11 | last_action_state | one-hot previous action of ally 7: action 11 |
| 166 | ally_7_last_action_12 | last_action_state | one-hot previous action of ally 7: action 12 |
| 167 | ally_7_last_action_13 | last_action_state | one-hot previous action of ally 7: action 13 |

## 9m_vs_10m

9 allied Marines vs 10 enemy Marines

Shape source: `9m_vs_10m/expert/qmix_2022-04-02_14-47-27/part_0.h5`

### Action Dimensions

| action_id | name | meaning |
| --- | --- | --- |
| 0 | no-op | no-op; usually only available for dead units |
| 1 | stop | stop |
| 2 | move_north | move_north |
| 3 | move_south | move_south |
| 4 | move_east | move_east |
| 5 | move_west | move_west |
| 6 | attack_enemy_0 | attack enemy unit 0 |
| 7 | attack_enemy_1 | attack enemy unit 1 |
| 8 | attack_enemy_2 | attack enemy unit 2 |
| 9 | attack_enemy_3 | attack enemy unit 3 |
| 10 | attack_enemy_4 | attack enemy unit 4 |
| 11 | attack_enemy_5 | attack enemy unit 5 |
| 12 | attack_enemy_6 | attack enemy unit 6 |
| 13 | attack_enemy_7 | attack enemy unit 7 |
| 14 | attack_enemy_8 | attack enemy unit 8 |
| 15 | attack_enemy_9 | attack enemy unit 9 |

### Observation Ranges

| component | range | dim | per_entity_dim |
| --- | --- | --- | --- |
| move_feats | [0, 4] | 4 |  |
| enemy_feats | [4, 54] | 50 | 5 |
| ally_feats | [54, 94] | 40 | 5 |
| own_feats | [94, 95] | 1 |  |

Observation feature names by index:

| index | name | group | meaning |
| --- | --- | --- | --- |
| 0 | move_north | move_feats | whether this movement direction is currently available for this observing agent |
| 1 | move_south | move_feats | whether this movement direction is currently available for this observing agent |
| 2 | move_east | move_feats | whether this movement direction is currently available for this observing agent |
| 3 | move_west | move_feats | whether this movement direction is currently available for this observing agent |
| 4 | enemy_0_available | enemy_feats | whether the corresponding attack action is currently available for this agent, i.e. the enemy is alive and in shooting range |
| 5 | enemy_0_distance | enemy_feats | normalized distance from this agent to the enemy |
| 6 | enemy_0_rel_x | enemy_feats | enemy x position relative to this agent, normalized by sight range |
| 7 | enemy_0_rel_y | enemy_feats | enemy y position relative to this agent, normalized by sight range |
| 8 | enemy_0_health | enemy_feats | enemy health fraction |
| 9 | enemy_1_available | enemy_feats | whether the corresponding attack action is currently available for this agent, i.e. the enemy is alive and in shooting range |
| 10 | enemy_1_distance | enemy_feats | normalized distance from this agent to the enemy |
| 11 | enemy_1_rel_x | enemy_feats | enemy x position relative to this agent, normalized by sight range |
| 12 | enemy_1_rel_y | enemy_feats | enemy y position relative to this agent, normalized by sight range |
| 13 | enemy_1_health | enemy_feats | enemy health fraction |
| 14 | enemy_2_available | enemy_feats | whether the corresponding attack action is currently available for this agent, i.e. the enemy is alive and in shooting range |
| 15 | enemy_2_distance | enemy_feats | normalized distance from this agent to the enemy |
| 16 | enemy_2_rel_x | enemy_feats | enemy x position relative to this agent, normalized by sight range |
| 17 | enemy_2_rel_y | enemy_feats | enemy y position relative to this agent, normalized by sight range |
| 18 | enemy_2_health | enemy_feats | enemy health fraction |
| 19 | enemy_3_available | enemy_feats | whether the corresponding attack action is currently available for this agent, i.e. the enemy is alive and in shooting range |
| 20 | enemy_3_distance | enemy_feats | normalized distance from this agent to the enemy |
| 21 | enemy_3_rel_x | enemy_feats | enemy x position relative to this agent, normalized by sight range |
| 22 | enemy_3_rel_y | enemy_feats | enemy y position relative to this agent, normalized by sight range |
| 23 | enemy_3_health | enemy_feats | enemy health fraction |
| 24 | enemy_4_available | enemy_feats | whether the corresponding attack action is currently available for this agent, i.e. the enemy is alive and in shooting range |
| 25 | enemy_4_distance | enemy_feats | normalized distance from this agent to the enemy |
| 26 | enemy_4_rel_x | enemy_feats | enemy x position relative to this agent, normalized by sight range |
| 27 | enemy_4_rel_y | enemy_feats | enemy y position relative to this agent, normalized by sight range |
| 28 | enemy_4_health | enemy_feats | enemy health fraction |
| 29 | enemy_5_available | enemy_feats | whether the corresponding attack action is currently available for this agent, i.e. the enemy is alive and in shooting range |
| 30 | enemy_5_distance | enemy_feats | normalized distance from this agent to the enemy |
| 31 | enemy_5_rel_x | enemy_feats | enemy x position relative to this agent, normalized by sight range |
| 32 | enemy_5_rel_y | enemy_feats | enemy y position relative to this agent, normalized by sight range |
| 33 | enemy_5_health | enemy_feats | enemy health fraction |
| 34 | enemy_6_available | enemy_feats | whether the corresponding attack action is currently available for this agent, i.e. the enemy is alive and in shooting range |
| 35 | enemy_6_distance | enemy_feats | normalized distance from this agent to the enemy |
| 36 | enemy_6_rel_x | enemy_feats | enemy x position relative to this agent, normalized by sight range |
| 37 | enemy_6_rel_y | enemy_feats | enemy y position relative to this agent, normalized by sight range |
| 38 | enemy_6_health | enemy_feats | enemy health fraction |
| 39 | enemy_7_available | enemy_feats | whether the corresponding attack action is currently available for this agent, i.e. the enemy is alive and in shooting range |
| 40 | enemy_7_distance | enemy_feats | normalized distance from this agent to the enemy |
| 41 | enemy_7_rel_x | enemy_feats | enemy x position relative to this agent, normalized by sight range |
| 42 | enemy_7_rel_y | enemy_feats | enemy y position relative to this agent, normalized by sight range |
| 43 | enemy_7_health | enemy_feats | enemy health fraction |
| 44 | enemy_8_available | enemy_feats | whether the corresponding attack action is currently available for this agent, i.e. the enemy is alive and in shooting range |
| 45 | enemy_8_distance | enemy_feats | normalized distance from this agent to the enemy |
| 46 | enemy_8_rel_x | enemy_feats | enemy x position relative to this agent, normalized by sight range |
| 47 | enemy_8_rel_y | enemy_feats | enemy y position relative to this agent, normalized by sight range |
| 48 | enemy_8_health | enemy_feats | enemy health fraction |
| 49 | enemy_9_available | enemy_feats | whether the corresponding attack action is currently available for this agent, i.e. the enemy is alive and in shooting range |
| 50 | enemy_9_distance | enemy_feats | normalized distance from this agent to the enemy |
| 51 | enemy_9_rel_x | enemy_feats | enemy x position relative to this agent, normalized by sight range |
| 52 | enemy_9_rel_y | enemy_feats | enemy y position relative to this agent, normalized by sight range |
| 53 | enemy_9_health | enemy_feats | enemy health fraction |
| 54 | ally_slot_0_visible | ally_feats | whether this other allied unit is visible to the observing agent |
| 55 | ally_slot_0_distance | ally_feats | normalized distance from this agent to the ally |
| 56 | ally_slot_0_rel_x | ally_feats | ally x position relative to this agent, normalized by sight range |
| 57 | ally_slot_0_rel_y | ally_feats | ally y position relative to this agent, normalized by sight range |
| 58 | ally_slot_0_health | ally_feats | ally health fraction |
| 59 | ally_slot_1_visible | ally_feats | whether this other allied unit is visible to the observing agent |
| 60 | ally_slot_1_distance | ally_feats | normalized distance from this agent to the ally |
| 61 | ally_slot_1_rel_x | ally_feats | ally x position relative to this agent, normalized by sight range |
| 62 | ally_slot_1_rel_y | ally_feats | ally y position relative to this agent, normalized by sight range |
| 63 | ally_slot_1_health | ally_feats | ally health fraction |
| 64 | ally_slot_2_visible | ally_feats | whether this other allied unit is visible to the observing agent |
| 65 | ally_slot_2_distance | ally_feats | normalized distance from this agent to the ally |
| 66 | ally_slot_2_rel_x | ally_feats | ally x position relative to this agent, normalized by sight range |
| 67 | ally_slot_2_rel_y | ally_feats | ally y position relative to this agent, normalized by sight range |
| 68 | ally_slot_2_health | ally_feats | ally health fraction |
| 69 | ally_slot_3_visible | ally_feats | whether this other allied unit is visible to the observing agent |
| 70 | ally_slot_3_distance | ally_feats | normalized distance from this agent to the ally |
| 71 | ally_slot_3_rel_x | ally_feats | ally x position relative to this agent, normalized by sight range |
| 72 | ally_slot_3_rel_y | ally_feats | ally y position relative to this agent, normalized by sight range |
| 73 | ally_slot_3_health | ally_feats | ally health fraction |
| 74 | ally_slot_4_visible | ally_feats | whether this other allied unit is visible to the observing agent |
| 75 | ally_slot_4_distance | ally_feats | normalized distance from this agent to the ally |
| 76 | ally_slot_4_rel_x | ally_feats | ally x position relative to this agent, normalized by sight range |
| 77 | ally_slot_4_rel_y | ally_feats | ally y position relative to this agent, normalized by sight range |
| 78 | ally_slot_4_health | ally_feats | ally health fraction |
| 79 | ally_slot_5_visible | ally_feats | whether this other allied unit is visible to the observing agent |
| 80 | ally_slot_5_distance | ally_feats | normalized distance from this agent to the ally |
| 81 | ally_slot_5_rel_x | ally_feats | ally x position relative to this agent, normalized by sight range |
| 82 | ally_slot_5_rel_y | ally_feats | ally y position relative to this agent, normalized by sight range |
| 83 | ally_slot_5_health | ally_feats | ally health fraction |
| 84 | ally_slot_6_visible | ally_feats | whether this other allied unit is visible to the observing agent |
| 85 | ally_slot_6_distance | ally_feats | normalized distance from this agent to the ally |
| 86 | ally_slot_6_rel_x | ally_feats | ally x position relative to this agent, normalized by sight range |
| 87 | ally_slot_6_rel_y | ally_feats | ally y position relative to this agent, normalized by sight range |
| 88 | ally_slot_6_health | ally_feats | ally health fraction |
| 89 | ally_slot_7_visible | ally_feats | whether this other allied unit is visible to the observing agent |
| 90 | ally_slot_7_distance | ally_feats | normalized distance from this agent to the ally |
| 91 | ally_slot_7_rel_x | ally_feats | ally x position relative to this agent, normalized by sight range |
| 92 | ally_slot_7_rel_y | ally_feats | ally y position relative to this agent, normalized by sight range |
| 93 | ally_slot_7_health | ally_feats | ally health fraction |
| 94 | own_health | own_feats | this agent's health fraction |

### State Ranges

| component | range | dim | per_entity_dim |
| --- | --- | --- | --- |
| ally_state | [0, 36] | 36 | 4 |
| enemy_state | [36, 66] | 30 | 3 |
| last_action_state | [66, 210] | 144 | 16 |

State feature names by index:

| index | name | group | meaning |
| --- | --- | --- | --- |
| 0 | ally_0_health | ally_state | ally health fraction |
| 1 | ally_0_weapon_cooldown | ally_state | ally weapon cooldown / energy-like combat feature |
| 2 | ally_0_rel_x | ally_state | ally x position relative to map center, normalized by max map x distance |
| 3 | ally_0_rel_y | ally_state | ally y position relative to map center, normalized by max map y distance |
| 4 | ally_1_health | ally_state | ally health fraction |
| 5 | ally_1_weapon_cooldown | ally_state | ally weapon cooldown / energy-like combat feature |
| 6 | ally_1_rel_x | ally_state | ally x position relative to map center, normalized by max map x distance |
| 7 | ally_1_rel_y | ally_state | ally y position relative to map center, normalized by max map y distance |
| 8 | ally_2_health | ally_state | ally health fraction |
| 9 | ally_2_weapon_cooldown | ally_state | ally weapon cooldown / energy-like combat feature |
| 10 | ally_2_rel_x | ally_state | ally x position relative to map center, normalized by max map x distance |
| 11 | ally_2_rel_y | ally_state | ally y position relative to map center, normalized by max map y distance |
| 12 | ally_3_health | ally_state | ally health fraction |
| 13 | ally_3_weapon_cooldown | ally_state | ally weapon cooldown / energy-like combat feature |
| 14 | ally_3_rel_x | ally_state | ally x position relative to map center, normalized by max map x distance |
| 15 | ally_3_rel_y | ally_state | ally y position relative to map center, normalized by max map y distance |
| 16 | ally_4_health | ally_state | ally health fraction |
| 17 | ally_4_weapon_cooldown | ally_state | ally weapon cooldown / energy-like combat feature |
| 18 | ally_4_rel_x | ally_state | ally x position relative to map center, normalized by max map x distance |
| 19 | ally_4_rel_y | ally_state | ally y position relative to map center, normalized by max map y distance |
| 20 | ally_5_health | ally_state | ally health fraction |
| 21 | ally_5_weapon_cooldown | ally_state | ally weapon cooldown / energy-like combat feature |
| 22 | ally_5_rel_x | ally_state | ally x position relative to map center, normalized by max map x distance |
| 23 | ally_5_rel_y | ally_state | ally y position relative to map center, normalized by max map y distance |
| 24 | ally_6_health | ally_state | ally health fraction |
| 25 | ally_6_weapon_cooldown | ally_state | ally weapon cooldown / energy-like combat feature |
| 26 | ally_6_rel_x | ally_state | ally x position relative to map center, normalized by max map x distance |
| 27 | ally_6_rel_y | ally_state | ally y position relative to map center, normalized by max map y distance |
| 28 | ally_7_health | ally_state | ally health fraction |
| 29 | ally_7_weapon_cooldown | ally_state | ally weapon cooldown / energy-like combat feature |
| 30 | ally_7_rel_x | ally_state | ally x position relative to map center, normalized by max map x distance |
| 31 | ally_7_rel_y | ally_state | ally y position relative to map center, normalized by max map y distance |
| 32 | ally_8_health | ally_state | ally health fraction |
| 33 | ally_8_weapon_cooldown | ally_state | ally weapon cooldown / energy-like combat feature |
| 34 | ally_8_rel_x | ally_state | ally x position relative to map center, normalized by max map x distance |
| 35 | ally_8_rel_y | ally_state | ally y position relative to map center, normalized by max map y distance |
| 36 | enemy_0_health | enemy_state | enemy health fraction |
| 37 | enemy_0_rel_x | enemy_state | enemy x position relative to map center, normalized by max map x distance |
| 38 | enemy_0_rel_y | enemy_state | enemy y position relative to map center, normalized by max map y distance |
| 39 | enemy_1_health | enemy_state | enemy health fraction |
| 40 | enemy_1_rel_x | enemy_state | enemy x position relative to map center, normalized by max map x distance |
| 41 | enemy_1_rel_y | enemy_state | enemy y position relative to map center, normalized by max map y distance |
| 42 | enemy_2_health | enemy_state | enemy health fraction |
| 43 | enemy_2_rel_x | enemy_state | enemy x position relative to map center, normalized by max map x distance |
| 44 | enemy_2_rel_y | enemy_state | enemy y position relative to map center, normalized by max map y distance |
| 45 | enemy_3_health | enemy_state | enemy health fraction |
| 46 | enemy_3_rel_x | enemy_state | enemy x position relative to map center, normalized by max map x distance |
| 47 | enemy_3_rel_y | enemy_state | enemy y position relative to map center, normalized by max map y distance |
| 48 | enemy_4_health | enemy_state | enemy health fraction |
| 49 | enemy_4_rel_x | enemy_state | enemy x position relative to map center, normalized by max map x distance |
| 50 | enemy_4_rel_y | enemy_state | enemy y position relative to map center, normalized by max map y distance |
| 51 | enemy_5_health | enemy_state | enemy health fraction |
| 52 | enemy_5_rel_x | enemy_state | enemy x position relative to map center, normalized by max map x distance |
| 53 | enemy_5_rel_y | enemy_state | enemy y position relative to map center, normalized by max map y distance |
| 54 | enemy_6_health | enemy_state | enemy health fraction |
| 55 | enemy_6_rel_x | enemy_state | enemy x position relative to map center, normalized by max map x distance |
| 56 | enemy_6_rel_y | enemy_state | enemy y position relative to map center, normalized by max map y distance |
| 57 | enemy_7_health | enemy_state | enemy health fraction |
| 58 | enemy_7_rel_x | enemy_state | enemy x position relative to map center, normalized by max map x distance |
| 59 | enemy_7_rel_y | enemy_state | enemy y position relative to map center, normalized by max map y distance |
| 60 | enemy_8_health | enemy_state | enemy health fraction |
| 61 | enemy_8_rel_x | enemy_state | enemy x position relative to map center, normalized by max map x distance |
| 62 | enemy_8_rel_y | enemy_state | enemy y position relative to map center, normalized by max map y distance |
| 63 | enemy_9_health | enemy_state | enemy health fraction |
| 64 | enemy_9_rel_x | enemy_state | enemy x position relative to map center, normalized by max map x distance |
| 65 | enemy_9_rel_y | enemy_state | enemy y position relative to map center, normalized by max map y distance |
| 66 | ally_0_last_action_0 | last_action_state | one-hot previous action of ally 0: action 0 |
| 67 | ally_0_last_action_1 | last_action_state | one-hot previous action of ally 0: action 1 |
| 68 | ally_0_last_action_2 | last_action_state | one-hot previous action of ally 0: action 2 |
| 69 | ally_0_last_action_3 | last_action_state | one-hot previous action of ally 0: action 3 |
| 70 | ally_0_last_action_4 | last_action_state | one-hot previous action of ally 0: action 4 |
| 71 | ally_0_last_action_5 | last_action_state | one-hot previous action of ally 0: action 5 |
| 72 | ally_0_last_action_6 | last_action_state | one-hot previous action of ally 0: action 6 |
| 73 | ally_0_last_action_7 | last_action_state | one-hot previous action of ally 0: action 7 |
| 74 | ally_0_last_action_8 | last_action_state | one-hot previous action of ally 0: action 8 |
| 75 | ally_0_last_action_9 | last_action_state | one-hot previous action of ally 0: action 9 |
| 76 | ally_0_last_action_10 | last_action_state | one-hot previous action of ally 0: action 10 |
| 77 | ally_0_last_action_11 | last_action_state | one-hot previous action of ally 0: action 11 |
| 78 | ally_0_last_action_12 | last_action_state | one-hot previous action of ally 0: action 12 |
| 79 | ally_0_last_action_13 | last_action_state | one-hot previous action of ally 0: action 13 |
| 80 | ally_0_last_action_14 | last_action_state | one-hot previous action of ally 0: action 14 |
| 81 | ally_0_last_action_15 | last_action_state | one-hot previous action of ally 0: action 15 |
| 82 | ally_1_last_action_0 | last_action_state | one-hot previous action of ally 1: action 0 |
| 83 | ally_1_last_action_1 | last_action_state | one-hot previous action of ally 1: action 1 |
| 84 | ally_1_last_action_2 | last_action_state | one-hot previous action of ally 1: action 2 |
| 85 | ally_1_last_action_3 | last_action_state | one-hot previous action of ally 1: action 3 |
| 86 | ally_1_last_action_4 | last_action_state | one-hot previous action of ally 1: action 4 |
| 87 | ally_1_last_action_5 | last_action_state | one-hot previous action of ally 1: action 5 |
| 88 | ally_1_last_action_6 | last_action_state | one-hot previous action of ally 1: action 6 |
| 89 | ally_1_last_action_7 | last_action_state | one-hot previous action of ally 1: action 7 |
| 90 | ally_1_last_action_8 | last_action_state | one-hot previous action of ally 1: action 8 |
| 91 | ally_1_last_action_9 | last_action_state | one-hot previous action of ally 1: action 9 |
| 92 | ally_1_last_action_10 | last_action_state | one-hot previous action of ally 1: action 10 |
| 93 | ally_1_last_action_11 | last_action_state | one-hot previous action of ally 1: action 11 |
| 94 | ally_1_last_action_12 | last_action_state | one-hot previous action of ally 1: action 12 |
| 95 | ally_1_last_action_13 | last_action_state | one-hot previous action of ally 1: action 13 |
| 96 | ally_1_last_action_14 | last_action_state | one-hot previous action of ally 1: action 14 |
| 97 | ally_1_last_action_15 | last_action_state | one-hot previous action of ally 1: action 15 |
| 98 | ally_2_last_action_0 | last_action_state | one-hot previous action of ally 2: action 0 |
| 99 | ally_2_last_action_1 | last_action_state | one-hot previous action of ally 2: action 1 |
| 100 | ally_2_last_action_2 | last_action_state | one-hot previous action of ally 2: action 2 |
| 101 | ally_2_last_action_3 | last_action_state | one-hot previous action of ally 2: action 3 |
| 102 | ally_2_last_action_4 | last_action_state | one-hot previous action of ally 2: action 4 |
| 103 | ally_2_last_action_5 | last_action_state | one-hot previous action of ally 2: action 5 |
| 104 | ally_2_last_action_6 | last_action_state | one-hot previous action of ally 2: action 6 |
| 105 | ally_2_last_action_7 | last_action_state | one-hot previous action of ally 2: action 7 |
| 106 | ally_2_last_action_8 | last_action_state | one-hot previous action of ally 2: action 8 |
| 107 | ally_2_last_action_9 | last_action_state | one-hot previous action of ally 2: action 9 |
| 108 | ally_2_last_action_10 | last_action_state | one-hot previous action of ally 2: action 10 |
| 109 | ally_2_last_action_11 | last_action_state | one-hot previous action of ally 2: action 11 |
| 110 | ally_2_last_action_12 | last_action_state | one-hot previous action of ally 2: action 12 |
| 111 | ally_2_last_action_13 | last_action_state | one-hot previous action of ally 2: action 13 |
| 112 | ally_2_last_action_14 | last_action_state | one-hot previous action of ally 2: action 14 |
| 113 | ally_2_last_action_15 | last_action_state | one-hot previous action of ally 2: action 15 |
| 114 | ally_3_last_action_0 | last_action_state | one-hot previous action of ally 3: action 0 |
| 115 | ally_3_last_action_1 | last_action_state | one-hot previous action of ally 3: action 1 |
| 116 | ally_3_last_action_2 | last_action_state | one-hot previous action of ally 3: action 2 |
| 117 | ally_3_last_action_3 | last_action_state | one-hot previous action of ally 3: action 3 |
| 118 | ally_3_last_action_4 | last_action_state | one-hot previous action of ally 3: action 4 |
| 119 | ally_3_last_action_5 | last_action_state | one-hot previous action of ally 3: action 5 |
| 120 | ally_3_last_action_6 | last_action_state | one-hot previous action of ally 3: action 6 |
| 121 | ally_3_last_action_7 | last_action_state | one-hot previous action of ally 3: action 7 |
| 122 | ally_3_last_action_8 | last_action_state | one-hot previous action of ally 3: action 8 |
| 123 | ally_3_last_action_9 | last_action_state | one-hot previous action of ally 3: action 9 |
| 124 | ally_3_last_action_10 | last_action_state | one-hot previous action of ally 3: action 10 |
| 125 | ally_3_last_action_11 | last_action_state | one-hot previous action of ally 3: action 11 |
| 126 | ally_3_last_action_12 | last_action_state | one-hot previous action of ally 3: action 12 |
| 127 | ally_3_last_action_13 | last_action_state | one-hot previous action of ally 3: action 13 |
| 128 | ally_3_last_action_14 | last_action_state | one-hot previous action of ally 3: action 14 |
| 129 | ally_3_last_action_15 | last_action_state | one-hot previous action of ally 3: action 15 |
| 130 | ally_4_last_action_0 | last_action_state | one-hot previous action of ally 4: action 0 |
| 131 | ally_4_last_action_1 | last_action_state | one-hot previous action of ally 4: action 1 |
| 132 | ally_4_last_action_2 | last_action_state | one-hot previous action of ally 4: action 2 |
| 133 | ally_4_last_action_3 | last_action_state | one-hot previous action of ally 4: action 3 |
| 134 | ally_4_last_action_4 | last_action_state | one-hot previous action of ally 4: action 4 |
| 135 | ally_4_last_action_5 | last_action_state | one-hot previous action of ally 4: action 5 |
| 136 | ally_4_last_action_6 | last_action_state | one-hot previous action of ally 4: action 6 |
| 137 | ally_4_last_action_7 | last_action_state | one-hot previous action of ally 4: action 7 |
| 138 | ally_4_last_action_8 | last_action_state | one-hot previous action of ally 4: action 8 |
| 139 | ally_4_last_action_9 | last_action_state | one-hot previous action of ally 4: action 9 |
| 140 | ally_4_last_action_10 | last_action_state | one-hot previous action of ally 4: action 10 |
| 141 | ally_4_last_action_11 | last_action_state | one-hot previous action of ally 4: action 11 |
| 142 | ally_4_last_action_12 | last_action_state | one-hot previous action of ally 4: action 12 |
| 143 | ally_4_last_action_13 | last_action_state | one-hot previous action of ally 4: action 13 |
| 144 | ally_4_last_action_14 | last_action_state | one-hot previous action of ally 4: action 14 |
| 145 | ally_4_last_action_15 | last_action_state | one-hot previous action of ally 4: action 15 |
| 146 | ally_5_last_action_0 | last_action_state | one-hot previous action of ally 5: action 0 |
| 147 | ally_5_last_action_1 | last_action_state | one-hot previous action of ally 5: action 1 |
| 148 | ally_5_last_action_2 | last_action_state | one-hot previous action of ally 5: action 2 |
| 149 | ally_5_last_action_3 | last_action_state | one-hot previous action of ally 5: action 3 |
| 150 | ally_5_last_action_4 | last_action_state | one-hot previous action of ally 5: action 4 |
| 151 | ally_5_last_action_5 | last_action_state | one-hot previous action of ally 5: action 5 |
| 152 | ally_5_last_action_6 | last_action_state | one-hot previous action of ally 5: action 6 |
| 153 | ally_5_last_action_7 | last_action_state | one-hot previous action of ally 5: action 7 |
| 154 | ally_5_last_action_8 | last_action_state | one-hot previous action of ally 5: action 8 |
| 155 | ally_5_last_action_9 | last_action_state | one-hot previous action of ally 5: action 9 |
| 156 | ally_5_last_action_10 | last_action_state | one-hot previous action of ally 5: action 10 |
| 157 | ally_5_last_action_11 | last_action_state | one-hot previous action of ally 5: action 11 |
| 158 | ally_5_last_action_12 | last_action_state | one-hot previous action of ally 5: action 12 |
| 159 | ally_5_last_action_13 | last_action_state | one-hot previous action of ally 5: action 13 |
| 160 | ally_5_last_action_14 | last_action_state | one-hot previous action of ally 5: action 14 |
| 161 | ally_5_last_action_15 | last_action_state | one-hot previous action of ally 5: action 15 |
| 162 | ally_6_last_action_0 | last_action_state | one-hot previous action of ally 6: action 0 |
| 163 | ally_6_last_action_1 | last_action_state | one-hot previous action of ally 6: action 1 |
| 164 | ally_6_last_action_2 | last_action_state | one-hot previous action of ally 6: action 2 |
| 165 | ally_6_last_action_3 | last_action_state | one-hot previous action of ally 6: action 3 |
| 166 | ally_6_last_action_4 | last_action_state | one-hot previous action of ally 6: action 4 |
| 167 | ally_6_last_action_5 | last_action_state | one-hot previous action of ally 6: action 5 |
| 168 | ally_6_last_action_6 | last_action_state | one-hot previous action of ally 6: action 6 |
| 169 | ally_6_last_action_7 | last_action_state | one-hot previous action of ally 6: action 7 |
| 170 | ally_6_last_action_8 | last_action_state | one-hot previous action of ally 6: action 8 |
| 171 | ally_6_last_action_9 | last_action_state | one-hot previous action of ally 6: action 9 |
| 172 | ally_6_last_action_10 | last_action_state | one-hot previous action of ally 6: action 10 |
| 173 | ally_6_last_action_11 | last_action_state | one-hot previous action of ally 6: action 11 |
| 174 | ally_6_last_action_12 | last_action_state | one-hot previous action of ally 6: action 12 |
| 175 | ally_6_last_action_13 | last_action_state | one-hot previous action of ally 6: action 13 |
| 176 | ally_6_last_action_14 | last_action_state | one-hot previous action of ally 6: action 14 |
| 177 | ally_6_last_action_15 | last_action_state | one-hot previous action of ally 6: action 15 |
| 178 | ally_7_last_action_0 | last_action_state | one-hot previous action of ally 7: action 0 |
| 179 | ally_7_last_action_1 | last_action_state | one-hot previous action of ally 7: action 1 |
| 180 | ally_7_last_action_2 | last_action_state | one-hot previous action of ally 7: action 2 |
| 181 | ally_7_last_action_3 | last_action_state | one-hot previous action of ally 7: action 3 |
| 182 | ally_7_last_action_4 | last_action_state | one-hot previous action of ally 7: action 4 |
| 183 | ally_7_last_action_5 | last_action_state | one-hot previous action of ally 7: action 5 |
| 184 | ally_7_last_action_6 | last_action_state | one-hot previous action of ally 7: action 6 |
| 185 | ally_7_last_action_7 | last_action_state | one-hot previous action of ally 7: action 7 |
| 186 | ally_7_last_action_8 | last_action_state | one-hot previous action of ally 7: action 8 |
| 187 | ally_7_last_action_9 | last_action_state | one-hot previous action of ally 7: action 9 |
| 188 | ally_7_last_action_10 | last_action_state | one-hot previous action of ally 7: action 10 |
| 189 | ally_7_last_action_11 | last_action_state | one-hot previous action of ally 7: action 11 |
| 190 | ally_7_last_action_12 | last_action_state | one-hot previous action of ally 7: action 12 |
| 191 | ally_7_last_action_13 | last_action_state | one-hot previous action of ally 7: action 13 |
| 192 | ally_7_last_action_14 | last_action_state | one-hot previous action of ally 7: action 14 |
| 193 | ally_7_last_action_15 | last_action_state | one-hot previous action of ally 7: action 15 |
| 194 | ally_8_last_action_0 | last_action_state | one-hot previous action of ally 8: action 0 |
| 195 | ally_8_last_action_1 | last_action_state | one-hot previous action of ally 8: action 1 |
| 196 | ally_8_last_action_2 | last_action_state | one-hot previous action of ally 8: action 2 |
| 197 | ally_8_last_action_3 | last_action_state | one-hot previous action of ally 8: action 3 |
| 198 | ally_8_last_action_4 | last_action_state | one-hot previous action of ally 8: action 4 |
| 199 | ally_8_last_action_5 | last_action_state | one-hot previous action of ally 8: action 5 |
| 200 | ally_8_last_action_6 | last_action_state | one-hot previous action of ally 8: action 6 |
| 201 | ally_8_last_action_7 | last_action_state | one-hot previous action of ally 8: action 7 |
| 202 | ally_8_last_action_8 | last_action_state | one-hot previous action of ally 8: action 8 |
| 203 | ally_8_last_action_9 | last_action_state | one-hot previous action of ally 8: action 9 |
| 204 | ally_8_last_action_10 | last_action_state | one-hot previous action of ally 8: action 10 |
| 205 | ally_8_last_action_11 | last_action_state | one-hot previous action of ally 8: action 11 |
| 206 | ally_8_last_action_12 | last_action_state | one-hot previous action of ally 8: action 12 |
| 207 | ally_8_last_action_13 | last_action_state | one-hot previous action of ally 8: action 13 |
| 208 | ally_8_last_action_14 | last_action_state | one-hot previous action of ally 8: action 14 |
| 209 | ally_8_last_action_15 | last_action_state | one-hot previous action of ally 8: action 15 |
