# Semantic Segment Skill v1: Team-Level Semantic Skill + Agent-Level Execution Skill

本文档用于指导后续代码修改。目标是在当前 HiSSD 风格的离线多任务 MARL 代码上，引入由 LF 语义分段监督的、变长、时间扩展技能。

核心观点：

```text
LF 分段不是简单替换一个 loss；
它把固定间隔 high-level update 推广为语义边界驱动的 variable-duration skill persistence。
```

## 1. 方法定位

我们要学习的技能包含两层：

```text
team-level semantic skill:
  描述全队当前处于什么协作阶段，例如 focus_fire / retreat / regroup。
  由所有智能体的观测或 hidden 表示聚合得到。
  在语义 segment 起点更新，在 segment 内保持。

agent-level execution skill:
  描述同一个 team skill 下，每个 agent 如何根据局部观测做微操。
  由每个 agent 的 local history / observation 生成。
  可以每个 timestep 更新。
```

因此低层策略应理解为：

```text
pi_i(a_t^i | tau_t^i, c_m, z_t^i)
```

其中：

- `c_m` 是当前 segment 的 team-level semantic skill。
- `z_t^i` 是 agent `i` 的 agent-level execution skill。
- `tau_t^i` 是 agent `i` 的局部历史或当前局部输入。

这样可以表达：

```text
全队处于同一个语义阶段；
每个 agent 在该阶段下执行不同微操；
segment 内 team skill 保持不变；
agent skill 保留 HiSSD 的局部适配与对比学习结构。
```

## 2. 和 HiSSD 中 c_step 的关系

当前代码中 high-level planner 的执行逻辑类似：

```python
if t % c_step == 0:
    update planner skill
else:
    keep previous planner skill
```

我们的语义分段机制在代码层面会接管这个更新职责：

```python
if boundary_t == 1:
    update team skill
else:
    keep previous team skill
```

但方法意义上，它不是简单把 `c_step` 替换成 `skill_flag`。

区别如下：

```text
c_step:
  固定更新周期。
  边界来自人工超参数。
  不提供语义标签。
  skill duration 固定。

semantic segment:
  变长更新周期。
  边界来自 LF-derived pseudo boundary。
  提供 skill_id / skill_embedding 语义监督。
  测试时由 learned boundary predictor 自主决定切换。
```

更准确的表述是：

```text
We generalize the fixed high-level update interval in HiSSD into a semantic,
variable-duration skill persistence mechanism guided by LF-derived trajectory
segmentation.
```

实现上可以保留 `c_step` 作为 fallback 或 max-duration 约束，但不再把它作为主要 skill boundary。

## 3. LF 分段数据的角色

增强后的离线数据中，每个 timestep 包含：

```text
skill_flag_t       当前 timestep 是否是新语义 segment 的起点
skill_id_t         当前 timestep 所属的语义技能类别
skill_embedding_t  当前语义技能名称对应的语言 embedding
```

这些信号只用于训练监督，不能作为测试时 policy input。

应避免使用以下说法：

```text
ground-truth skill boundary
ground-truth skill label
```

更合适的说法：

```text
LF-derived pseudo boundary
weak semantic supervision
semantic segment annotation
```

## 4. 模型框架

### 4.1 Agent Encoder

每个 agent 先根据局部输入得到表示：

```text
h_t^i = Enc(tau_t^i)
```

这里的 `tau_t^i` 可以包含：

- local observation
- last action
- agent id
- recurrent hidden state

这部分可以沿用当前 `PlannerModel` 中对 own/enemy/ally observation 的编码结构。

### 4.2 Team-Level Semantic Planner

将所有 agent 表示聚合成 team 表示：

```text
H_t = TeamEncoder({h_t^i}_{i=1}^K)
```

推荐第一版使用 permutation-invariant aggregation：

```text
H_t = mean_i h_t^i
```

之后可以替换成 attention pooling。

team planner 输出：

```text
b_t = P(boundary | H_t)
p_t = P(team semantic skill | H_t)
e_hat_t = SemanticProj(H_t)
c_candidate_t = TeamSkillProj(H_t, p_t)
```

其中：

- `b_t` 用 `skill_flag_t` 监督。
- `p_t` 用 `skill_id_t` 监督。
- `e_hat_t` 用 `skill_embedding_t` 做 alignment。
- `c_candidate_t` 是实际输入 decoder 的候选 team skill 表示。

重要原则：

```text
语义 head 监督的表示必须和控制路径相关；
不要只在一个旁路 hidden 上做 semantic auxiliary loss。
```

### 4.3 Variable-Duration Skill Persistence

训练阶段可以使用 LF boundary 进行 teacher-forcing：

```python
if skill_flag_t == 1:
    c_current = c_candidate_t
else:
    c_current = c_current
```

测试或未见任务执行阶段不能使用 `skill_flag_t`，应使用 learned boundary：

```python
if sigmoid(boundary_logits_t) > threshold:
    c_current = c_candidate_t
else:
    c_current = c_current
```

为了防止测试时长期不切换，可以加入：

```text
min_duration
max_duration
boundary threshold
```

推荐第一版：

```text
min_duration = 1
max_duration = configurable fallback
threshold = 0.5 or tuned on validation tasks
```

### 4.4 Agent-Level Execution Skill

在当前 team skill `c_current` 条件下，每个 agent 生成个体化执行 skill：

```text
z_t^i = AgentSkillEncoder(h_t^i, c_current)
```

这部分应保留 HiSSD 原本的 task-specific / discriminator / contrastive 分支思想。

含义是：

```text
team skill 决定协作语义阶段；
agent skill 决定同一阶段下每个 agent 的局部执行差异。
```

### 4.5 Low-Level Decoder

低层 decoder 使用：

```text
Q_i(a_t^i | h_t^i, c_current, z_t^i)
```

或者 policy 形式：

```text
pi_i(a_t^i | h_t^i, c_current, z_t^i)
```

关键实现要求：

```text
c_current 必须真实进入 action/value decoder；
segment 内所有 timestep 的 action/value loss 都要回传到同一个 held team skill。
```

否则 semantic skill 仍然只是 auxiliary predictor，而不是真正的 temporally extended control variable。

## 5. 训练流程

### 5.1 Offline Dataset

离线 batch 需要包含原始字段：

```text
obs
state
actions
actions_onehot
avail_actions
reward
terminated
filled
```

以及 LF 增强字段：

```text
skill_flag
skill_id
skill_embedding
```

训练时不把 `skill_id / skill_embedding` 拼进 policy input，只用于 loss。

### 5.2 Teacher-Forced Persistence

训练第一版建议使用 LF boundary 做 persistence teacher forcing：

```text
for t in episode:
  h_t^{1:K} = AgentEncoder(obs_t^{1:K})
  H_t = TeamEncoder(h_t^{1:K})

  boundary_logits_t, skill_logits_t, semantic_pred_t, c_candidate_t = TeamPlanner(H_t)

  if skill_flag_t == 1 or t == 0:
      c_current = c_candidate_t
  else:
      c_current = c_current

  z_t^i = AgentSkillEncoder(h_t^i, c_current)
  Q_t^i = Decoder(h_t^i, c_current, z_t^i)
```

注意：

```text
team skill 更新是 sparse 的；
team skill 使用是 dense 的；
动作/value 训练信号覆盖整个 segment。
```

### 5.3 Loss

总 loss 推荐：

```text
L_total =
    L_low_level_action_or_value
  + lambda_plan * L_planner
  + lambda_b    * L_boundary
  + lambda_y    * L_team_skill_cls
  + lambda_e    * L_semantic_align
  + lambda_ssl  * L_agent_contrastive
```

#### Low-Level Action / Value Loss

沿用当前 offline MARL 的 action/value 训练目标。

关键变化是 decoder 条件里要有 held team skill：

```text
Q_i(a_t^i | h_t^i, c_current, z_t^i)
```

#### Boundary Loss

```text
L_boundary = BCE(boundary_logits_t, skill_flag_t)
```

由于 boundary 比例通常较小，建议后续加入 class balancing：

```text
positive boundary weight > negative non-boundary weight
```

#### Team Skill Classification Loss

```text
L_team_skill_cls = CE(skill_logits_t, skill_id_t)
```

第一版可以 dense supervision：

```text
对所有有效 timestep 计算 CE。
```

更稳的版本是 segment-balanced：

```text
每个 segment 内平均，再对 segment 平均；
避免长 segment 主导训练。
```

#### Semantic Alignment Loss

```text
L_semantic_align = 1 - cosine(semantic_pred_t, skill_embedding_t)
```

`skill_embedding_t` 只作为 target，不能作为输入。

#### HISSD Planner Loss

不建议直接删除原 HiSSD planner loss。

理由：

```text
原文 ablation 中 without planner 掉点明显；
planner loss 提供 transition/value-relevant representation learning；
LF label 是弱监督，单靠 semantic CE 容易学成分类器。
```

第一版建议保留原 planner loss 作为 stabilizer：

```text
L_planner = L_HISSD_planner
```

但在方法解释中要说明它目前是 representation regularization / dynamics-aware auxiliary loss。

后续更理想的是改成 segment-aware planner loss：

```text
L_seg_dyn =
  || Pred(H_{b_m}, c_m, d_m) - H_{e_m} ||^2

L_seg_return =
  || PredReturn(H_{b_m}, c_m, d_m) - R_m ||^2
```

其中：

```text
d_m = segment duration
R_m = discounted cumulative reward within segment
```

#### Agent-Level Contrastive Loss

保留 HiSSD 的 discriminator / contrastive loss，但语义解释应改为：

```text
contrastive loss 主要约束 agent-level execution skill / task-specific skill；
semantic LF loss 主要约束 team-level skill。
```

这样 team skill 和 agent skill 分工明确，不互相抢解释权。

## 6. 测试和未见任务执行

测试时没有 LF label。

不能使用：

```text
skill_flag
skill_id
skill_embedding
```

测试流程应为：

```text
initialize c_current = zeros or first candidate skill
duration_counter = 0

for each timestep t:
  h_t^{1:K} = AgentEncoder(obs_t^{1:K})
  H_t = TeamEncoder(h_t^{1:K})

  boundary_logits_t, skill_logits_t, semantic_pred_t, c_candidate_t = TeamPlanner(H_t)

  switch = sigmoid(boundary_logits_t) > threshold
  switch = switch and duration_counter >= min_duration
  switch = switch or duration_counter >= max_duration

  if switch or t == 0:
      c_current = c_candidate_t
      duration_counter = 0
  else:
      keep c_current
      duration_counter += 1

  for each agent i:
      z_t^i = AgentSkillEncoder(h_t^i, c_current)
      Q_t^i = Decoder(h_t^i, c_current, z_t^i)
      a_t^i = action_selector(Q_t^i)
```

这里有一个必须明确的 CTDE 问题：

```text
如果测试时允许 centralized team planner:
  TeamEncoder 可以直接使用所有 agent observation / hidden。

如果测试时要求 decentralized execution:
  需要训练 decentralized student planner，
  或让每个 agent 从 local history 预测共享 team skill，
  并用 centralized planner 作为 teacher 做 distillation。
```

第一版代码如果沿用 centralized controller，需要在文档中明确该假设。

## 7. 推荐代码实施顺序

### Stage 1: Refactor Semantic Head to Team-Level

当前实现是每个 agent 输出 semantic auxiliary，然后在 learner 中对 agent 维度取平均。

建议改为：

```text
PlannerModel.forward(...)
  -> agent planner embeddings h_t^{1:K}
  -> TeamAggregator
  -> team boundary / skill / semantic heads
```

输出：

```text
boundary_logits: [batch, 1]
skill_logits:    [batch, semantic_num_skills]
semantic_pred:   [batch, semantic_embedding_dim]
team_skill:      [batch, team_skill_dim]
agent_embs:      [batch, n_agents, entity_embed_dim]
```

### Stage 2: Add Persistent Team Skill State

在 controller 中维护：

```text
self.current_team_skill
self.team_skill_duration
```

训练时：

```text
use batch["skill_flag"] for teacher-forced update
```

测试时：

```text
use predicted boundary logits
```

### Stage 3: Feed Held Team Skill into Decoder

修改 decoder 输入，使其真实依赖：

```text
held team skill c_current
agent-level skill z_t^i
local observation embedding h_t^i
```

第一版可以简单 concat：

```text
decoder_input_i = concat(h_t^i, c_current, z_t^i)
```

之后可以换成 FiLM / gating。

### Stage 4: Update Loss

保留当前 HiSSD planner loss，同时增加 team-level semantic loss：

```text
L_boundary
L_team_skill_cls
L_semantic_align
```

注意把 loss 从 agent-mean auxiliary 改成 team-level auxiliary。

### Stage 5: Segment-Balanced Loss

在第一版跑通后，加入 segment-balanced aggregation：

```text
每个 segment 内先平均；
再对 segments 平均。
```

避免长 segment 过度影响 `L_team_skill_cls` 和 action/value gradient。

### Stage 6: Segment-Aware Planner Loss

将原 HiSSD planner loss 从 step/c_step transition 逐步升级为：

```text
segment transition prediction
segment return prediction
option-level value regularization
```

这一步可以作为论文中的 stronger version 或 ablation。

## 8. 当前代码中的对应修改点

主要涉及：

```text
src/modules/agents/multi_task/hissd_agent.py
  PlannerModel
  Decoder
  Discriminator / contrastive branch

src/controllers/multi_task/mt_hissd_controller.py
  forward
  forward_planner
  persistent team skill state
  train/test boundary update logic

src/learners/multi_task/hissd_learner.py
  train_planner
  semantic planner loss
  segment-balanced loss

src/config/algs/hissd.yaml
  enable semantic skill
  team skill dim
  boundary threshold
  min/max duration
  semantic loss coefficients
```

当前代码已有：

```text
semantic_skill_supervision
semantic_num_skills
semantic_embedding_dim
semantic_boundary_coef
semantic_skill_coef
semantic_align_coef
```

建议新增：

```yaml
team_skill_dim: 64
team_skill_aggregator: "mean"
semantic_boundary_threshold: 0.5
semantic_min_duration: 1
semantic_max_duration: 20
semantic_teacher_forcing: True
segment_balanced_loss: False
segment_planner_loss: False
```

## 9. 需要做的 Ablation

建议至少比较：

```text
1. HiSSD baseline
2. + semantic auxiliary only
3. + team-level semantic planner
4. + persistent team skill
5. + agent-level contrastive retained
6. without HISSD planner loss
7. segment-aware planner loss replacing original planner loss
```

其中 `without HISSD planner loss` 很重要，因为原文表明 planner loss 有明显贡献。我们预期：

```text
直接去掉 planner loss 可能掉点；
保留 planner loss 更稳；
segment-aware planner loss 在方法上最一致，但实现和调参成本更高。
```

## 10. 最终方法一句话

```text
We learn a semantic, variable-duration team-level skill from LF-derived trajectory
segments, keep it persistent within each segment, and condition agent-level
execution skills on it so that agents can perform different local micro-actions
under the same team semantic intention.
```

中文表述：

```text
我们利用 LF 生成的轨迹语义分段监督一个变长持续的 team-level semantic skill，
该 skill 在 segment 内保持不变，并作为条件引导每个 agent 生成个体化 execution skill，
从而同时获得语义可解释性、时间扩展性和多智能体微操差异性。
```
