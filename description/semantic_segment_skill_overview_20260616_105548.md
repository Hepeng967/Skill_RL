# Semantic Segment Skill 方法总览

本文档用于说明当前 `/data/hp/SKILL_RL/new/code` 中语义分段时间扩展技能方法的完整逻辑，覆盖前期 LF 语义标注、离线数据增强、模型训练、测试执行，以及当前代码中的主要落点。

当前方法的核心目标是：

```text
在离线多任务 MARL 中，利用 LF 生成的语义分段监督，学习一个 team-level、可解释、变长持续的 semantic skill；
同时保留 HiSSD 原有 agent-level / task-specific skill 分支，用于表达同一团队意图下不同 agent 的局部微操差异。
```

## 1. 整体思路

原始 HiSSD 中，high-level planner 产生 common skill，low-level decoder 和 discriminator/task-specific 分支共同完成动作重构、价值学习和对比学习。

我们现在做的修改不是简单增加一个 semantic auxiliary loss，而是把 LF 分段引入 high-level skill 的时间结构中：

```text
LF semantic segment:
  给出当前轨迹中什么时候发生语义阶段切换，以及当前阶段是什么技能。

Team-level semantic planner:
  从所有 agent 的 planner 表示中聚合 team representation，预测 boundary / skill id / semantic embedding / team skill。

Persistent team skill:
  训练时根据 LF boundary teacher-forcing 更新；segment 内保持不变。
  测试时根据 learned boundary predictor 更新；不再使用 LF label。

Agent-level execution skill:
  保留 HiSSD discriminator / contrastive 分支，让每个 agent 在同一个 team skill 下生成不同微操。
```

可以把整体策略理解为：

```text
team skill c_m:
  表示全队当前语义意图，例如 focus_fire / retreat / regroup。

agent execution skill z_t^i:
  表示 agent i 在当前 team skill 下，结合自身局部观测执行什么微操。

low-level decoder:
  Q_i(a_t^i | local obs/history, held team skill c_m, agent skill z_t^i)
```

## 2. 前期 LF 语义分段

### 2.1 LF 的作用

SMAC 原始轨迹是数值 observation/action/state，LLM 很难直接稳定理解完整轨迹。因此当前流程不是让 LLM 直接标原始轨迹，而是通过 Label Function 迭代产生弱语义监督。

LF 处理后的增强数据为每个 timestep 提供：

```text
skill_flag_t:
  当前 timestep 是否是一个新语义 segment 的起点。

skill_id_t:
  当前 timestep 所属的语义技能类别。

skill_embedding_t:
  当前语义技能名称对应的语言 embedding。
```

这些标签的地位是：

```text
LF-derived pseudo label
weak semantic supervision
semantic segment annotation
```

不要把它们写成环境真实给出的 ground truth。

### 2.2 数据增强结果

当前训练依赖增强后的离线数据字段：

```text
obs
state
actions
actions_onehot
avail_actions
reward
terminated
filled
skill_flag
skill_id
skill_embedding
```

其中 `skill_flag / skill_id / skill_embedding` 只用于训练监督，不作为测试时 policy input。

当前代码中，learner 会通过 `_has_semantic_skill_data(batch)` 检查 batch 是否包含这三个字段。若缺失，则语义监督 loss 自动退化为 0。

代码位置：

```text
src/learners/multi_task/hissd_learner.py
  _has_semantic_skill_data
  _compute_semantic_planner_loss
```

## 3. 模型结构

### 3.1 Planner 表示

每个 agent 先经过 HiSSD 原有 planner 得到 planner embedding：

```text
h_t^i = PlannerEncoder(tau_t^i)
```

其中 `tau_t^i` 包含当前 local observation、last action、agent id 和 hidden state。

当前实现中，planner 输出仍包含 own/enemy/ally 三类 embedding：

```text
[own_out_h, enemy_out_h, ally_out_h]
```

### 3.2 Team-Level Semantic Planner

当前版本将所有 agent 的 own planner embedding 做 mean pooling，得到 team-level 表示：

```text
H_t = mean_i h_t^i
```

基于 `H_t` 输出四个量：

```text
boundary_logits_t:
  是否切换 team skill。

skill_logits_t:
  当前 team-level semantic skill 的类别分布。

semantic_embedding_t:
  当前 planner 表示投影到语言 embedding 空间。

team_skill_t:
  实际进入 decoder 的 candidate team skill 表示。
```

代码位置：

```text
src/modules/agents/multi_task/hissd_agent.py
  PlannerModel.forward_aux
  boundary_head
  skill_cls_head
  semantic_proj
  team_skill_head
```

这一步对应文档里的：

```text
H_t = TeamEncoder(agent planner embeddings)
b_t = P(boundary | H_t)
p_t = P(skill id | H_t)
e_hat_t = SemanticProj(H_t)
c_candidate_t = TeamSkillProj(H_t)
```

### 3.3 Persistent Team Skill

当前方法引入一个持续变量：

```text
current_team_skill
team_skill_duration
```

训练时：

```python
if t == 0 or skill_flag_t == 1:
    current_team_skill = candidate_team_skill_t
else:
    current_team_skill = current_team_skill
```

测试时：

```python
if sigmoid(boundary_logits_t) > semantic_boundary_threshold:
    current_team_skill = candidate_team_skill_t
else:
    current_team_skill = current_team_skill
```

并可通过：

```text
semantic_min_duration
semantic_max_duration
semantic_boundary_threshold
```

控制切换频率。

代码位置：

```text
src/controllers/multi_task/mt_hissd_controller.py
  current_team_skill
  team_skill_duration
  _semantic_switch_mask
  _update_team_skill_state
```

### 3.4 Decoder 使用 Team Skill

当前实现不是只把 semantic skill 当作旁路分类 head，而是让 `team_skill` 进入 decoder。

实现方式是第一版的轻量融合：

```text
team_skill -> Linear(team_skill_dim, entity_embed_dim)
team_hidden 加到 own planner embedding 上
再进入 decoder transformer
```

代码位置：

```text
src/modules/agents/multi_task/hissd_agent.py
  Decoder.team_skill_enc
  Decoder.forward(..., team_skill=None)
```

含义是：

```text
team skill 控制全队当前语义意图；
discriminator / contrastive 分支继续提供 agent-level execution skill；
decoder 同时看到 local obs、held team skill、agent-level skill。
```

## 4. 训练逻辑

当前训练包含三类主要信号。

### 4.1 Low-Level Action Reconstruction / VAE Loss

HiSSD 原来会按 `c_step` 采样 planner skill，再用 decoder 重构动作。

当前启用：

```yaml
semantic_persistent_team_skill: True
semantic_teacher_forcing: True
```

因此 `train_vae` 中的动作重构改为：

```text
for t in episode:
  planner_out_t = Planner(obs_t)
  aux_t = TeamSemanticPlanner(planner_out_t)

  if t == 0 or skill_flag_t == 1:
      current_team_skill = aux_t.team_skill
  else:
      current_team_skill = current_team_skill

  discr_h_t = Discriminator(obs_t)
  action_logits_t = Decoder(obs_t, planner_out_t, discr_h_t, current_team_skill)
  accumulate CE(action_logits_t, action_t)
```

这实现了：

```text
team skill 更新是 sparse 的；
team skill 使用是 dense 的；
segment 内每个 timestep 的动作 loss 都会回传到 held team skill。
```

代码位置：

```text
src/learners/multi_task/hissd_learner.py
  train_vae
```

### 4.2 Semantic Planner Loss

语义 loss 作用于 team-level planner output：

```text
L_boundary = BCE(boundary_logits_t, skill_flag_t)
L_skill = CE(skill_logits_t, skill_id_t)
L_align = 1 - cosine(semantic_embedding_t, skill_embedding_t)
```

总语义 loss：

```text
L_semantic =
    semantic_boundary_coef * L_boundary
  + semantic_skill_coef    * L_skill
  + semantic_align_coef    * L_align
```

当前配置：

```yaml
semantic_boundary_coef: 1.0
semantic_skill_coef: 1.0
semantic_align_coef: 0.1
semantic_boundary_skill_weight: 1.0
```

代码位置：

```text
src/learners/multi_task/hissd_learner.py
  _compute_semantic_planner_loss
  train_planner
```

### 4.3 HiSSD Planner Loss 保留

当前没有删除原 HiSSD planner loss。

原因是：

```text
原文 ablation 中 without planner 掉点明显；
planner loss 能提供 transition/value-relevant representation learning；
LF label 是弱监督，单靠 skill classification 容易学成语义分类器。
```

所以当前总训练目标可以概括为：

```text
L_total =
    L_action_or_vae
  + beta * L_agent_contrastive
  + L_value
  + L_HiSSD_planner
  + L_semantic
```

其中：

```text
L_semantic 约束 team-level semantic skill；
L_agent_contrastive 保留 agent-level / task-specific execution skill；
L_HiSSD_planner 作为 dynamics/value-aware representation stabilizer。
```

## 5. 执行与测试逻辑

测试或未见任务执行时，不能使用：

```text
skill_flag
skill_id
skill_embedding
```

执行流程为：

```text
initialize current_team_skill = None
initialize team_skill_duration = 0

for each timestep t:
  planner_out_t = Planner(obs_t)
  aux_t = TeamSemanticPlanner(planner_out_t)

  if t == 0:
      switch = True
  else:
      switch = sigmoid(aux_t.boundary_logits) > semantic_boundary_threshold
      switch = switch and duration >= semantic_min_duration
      switch = switch or duration >= semantic_max_duration

  if switch:
      current_team_skill = aux_t.team_skill
      duration = 0
  else:
      keep current_team_skill
      duration += 1

  discr_h_t = Discriminator(obs_t)
  q_t = Decoder(obs_t, planner_out_t, discr_h_t, current_team_skill)
  action = action_selector(q_t, avail_actions_t)
```

代码位置：

```text
src/controllers/multi_task/mt_hissd_controller.py
  forward
  _semantic_switch_mask
  _update_team_skill_state
```

当前第一版使用 centralized team planner 假设：

```text
TeamEncoder 使用所有 agent 的 planner embedding 做 mean pooling。
```

如果后续要严格 decentralized execution，需要增加 decentralized student planner 或 communication/leader signal 说明。

## 6. 和 c_step 的关系

当前方法不是简单把 `c_step` 替换成 `skill_flag`。

更准确地说：

```text
c_step 是固定时间间隔的 skill update；
semantic segment 是 LF pseudo-boundary 引导的 variable-duration skill persistence。
```

代码层面：

```text
当 semantic_persistent_team_skill=True:
  动作训练和执行主要由 skill_flag / boundary predictor 控制 team skill 更新。

当 semantic_persistent_team_skill=False:
  可以退回原 HiSSD 的 c_step 更新逻辑。
```

当前配置中：

```yaml
c_step: 1
semantic_persistent_team_skill: True
```

因此主要使用语义 boundary 机制，而不是固定间隔机制。

## 7. 当前配置与运行

主要配置位于：

```text
src/config/algs/hissd.yaml
src/config/envs/sc2_offline.yaml
src/config/default.yaml
run_hissd_background.sh
```

当前关键参数：

```yaml
semantic_skill_supervision: True
semantic_persistent_team_skill: True
team_skill_dim: 64
semantic_boundary_threshold: 0.5
semantic_min_duration: 1
semantic_max_duration: 20
semantic_teacher_forcing: True

batch_size: 32
buffer_size: 32
t_max: 35000
save_model_interval: 5000
use_tensorboard: True
```

后台运行脚本：

```bash
bash /data/hp/SKILL_RL/new/code/run_hissd_background.sh
```

脚本会使用当前环境中的 `python`，若不存在则 fallback 到 `python3`。

## 8. 当前实现边界

当前版本已经实现：

```text
1. LF semantic fields 进入 offline batch。
2. team-level semantic planner head。
3. team_skill 进入 decoder 控制路径。
4. 训练时 skill_flag teacher-forced persistence。
5. 测试时 learned boundary predictor hard switch。
6. HiSSD planner loss 和 contrastive loss 保留。
7. TensorBoard 打开，训练步数与保存间隔调整。
```

当前版本暂未完整实现：

```text
1. segment-balanced action loss。
2. segment-level dynamics prediction。
3. option-level / SMDP planner value backup。
4. shuffled team skill negative loss。
5. decentralized student planner。
```

这些可以作为后续 Stage 2 / Stage 3 扩展。

## 9. 方法一句话

```text
We use LF-derived semantic trajectory segmentation to supervise a variable-duration
team-level skill, keep this skill persistent within each semantic segment, and
condition the HiSSD low-level decoder on it while retaining agent-level contrastive
execution skills for local micro-control.
```

中文概括：

```text
我们用 LF 生成的语义分段监督一个变长持续的 team-level semantic skill；
训练时用 pseudo boundary 进行 teacher-forced skill persistence，测试时由 learned boundary predictor 自主切换；
同时保留 HiSSD 的 agent-level contrastive / task-specific skill 分支，使同一团队语义意图下的不同 agent 能执行不同局部微操。
```

## 10. 当前北京时间

```text
20260616_105548
```
