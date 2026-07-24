# Semantic Segment Skill Overview: LF Segmentation to Training and Execution

本文档基于 `/data/hp/SKILL_RL/new/code` 当前代码状态，梳理我们现在的方法逻辑：前期如何用 Label Function 生成语义分段，训练阶段如何把这些弱监督接入 HiSSD，执行/测试阶段如何在没有 LF 标签的情况下自主切换 skill。

核心目标是：

```text
在离线多任务 MARL 中学习一个有语义、变长、时间扩展的 team-level skill，
并让每个 agent 在该 team skill 条件下保留自己的局部微操能力。
```

## 1. 总体方法定位

当前方法不是简单给 HiSSD 加一个分类辅助 loss，而是把 HiSSD 中 high-level skill 的更新方式从固定间隔或 step-wise 推断，改成由语义边界驱动的 variable-duration persistence。

整体结构是两层：

```text
team-level semantic skill c_t:
  描述全队当前协作阶段。
  例如 focus_fire / regroup / retreat / advance。
  由所有 agent 的 planner 表示聚合得到。
  在一个语义 segment 内保持不变。

agent-level execution skill z_t^i:
  描述 agent i 在当前 team skill 下如何做局部执行。
  保留 HiSSD 原来的 discriminator / contrastive 分支。
  可以每个 timestep 根据局部状态变化。
```

低层动作模型可以理解为：

```text
Q_i(a_t^i | tau_t^i, c_current, z_t^i)
```

其中：

- `tau_t^i` 是 agent 局部观测、last action、agent id 和 hidden state。
- `c_current` 是当前持续执行的 team-level semantic skill。
- `z_t^i` 是 agent-level execution skill。

这样做的直觉是：

```text
全队共享同一个语义意图；
不同 agent 在同一语义意图下执行不同微操；
team skill 低频切换；
primitive action 高频执行。
```

## 2. 前期 LF 语义分段

前期流程位于：

```text
skill/Label_function*
enhance_dataset_with_lf.py
run_enhance_dataset_with_lf.sh
```

Label Function 的作用是从离线轨迹中产生 weak semantic segmentation。它不是环境真值，也不是测试时输入，而是训练阶段的弱监督。

增强后的 H5 数据会新增三个字段：

```text
skill_flag:      [episodes, max_t, 1]
skill_id:        [episodes, max_t, 1]
skill_embedding: [episodes, max_t, embedding_dim]
```

三个字段含义：

```text
skill_flag_t:
  当前 timestep 是否是一个新语义 segment 的起点。
  1 表示需要更新 high-level team skill。
  0 表示沿用上一 team skill。

skill_id_t:
  当前 timestep 所属的语义技能类别。
  例如 focus_fire / move_together / retreat 等 LF 定义的技能。

skill_embedding_t:
  当前语义技能名称对应的语言 embedding。
  只作为 semantic alignment target 使用。
```

必须强调：

```text
skill_flag / skill_id / skill_embedding 只用于训练监督；
测试和未见任务执行时不能读取这些字段。
```

因此文档和论文中应使用：

```text
LF-derived pseudo boundary
weak semantic supervision
semantic segment annotation
```

而不要说：

```text
ground-truth boundary
ground-truth skill label
```

## 3. 数据进入训练

离线训练仍使用 HiSSD 的 offline multi-task pipeline。数据由 `OfflineBuffer` 读取，增强字段会随 H5 key 一起进入 batch。

核心 batch 字段包括：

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

训练代码中通过：

```python
_has_semantic_skill_data(batch)
```

判断 batch 是否包含语义监督字段。只有当以下字段同时存在时，semantic supervision 才启用：

```text
skill_flag
skill_id
skill_embedding
```

这保证普通 HiSSD 数据仍然可以跑，只是不会启用语义分段监督。

## 4. 模型结构

### 4.1 Planner 表示

每个 agent 先经过 HiSSD 原有 `PlannerModel`，得到 agent-wise planner embedding：

```text
h_t^i = PlannerEncoder(tau_t^i)
```

当前代码中，planner 会输出 own/enemy/ally 三类 embedding，经 `forward_planner_feedforward(..., forward_type="action")` 得到用于动作 decoder 的 high-level 表示。

### 4.2 Team-Level Semantic Planner

当前实现中，semantic head 不再把每个 agent 当成独立语义标签预测器，而是先对 agent 表示做 team aggregation：

```text
H_t = mean_i h_t^i
```

然后由 team-level heads 输出：

```text
boundary_logits_t  = BoundaryHead(H_t)
skill_logits_t     = SkillClsHead(H_t)
semantic_pred_t    = SemanticProj(H_t)
team_skill_t       = TeamSkillHead(H_t)
```

对应代码位置：

```text
src/modules/agents/multi_task/hissd_agent.py
  PlannerModel.forward_aux
```

这些输出的角色是：

```text
boundary_logits_t:
  学习什么时候切换 team skill。

skill_logits_t:
  学习当前 team semantic skill 的类别。

semantic_pred_t:
  对齐 LF 语义技能的 language embedding。

team_skill_t:
  实际进入 low-level decoder 的 team-level skill 表示。
```

这里最重要的一点是：

```text
语义监督不是只挂在旁路 hidden 上；
team_skill_t 会真实进入 decoder，影响动作输出。
```

### 4.3 Decoder 中使用 Team Skill

当前 decoder 接收：

```text
agent local encoding
planner action embedding
agent-level discriminator skill
held team skill
```

实现上，`team_skill` 会经过 `team_skill_enc` 映射到 `entity_embed_dim`，再注入到 own planner embedding 中：

```text
own_emb_inputs = own_emb_inputs + TeamSkillEnc(team_skill)
```

对应代码位置：

```text
src/modules/agents/multi_task/hissd_agent.py
  Decoder.forward(..., team_skill=None)
```

这样，低层动作 Q 输出依赖于当前持续的 team-level semantic skill。

## 5. 训练阶段逻辑

训练阶段主要包含三类信号：

```text
1. 原 HiSSD action/value/planner/contrastive 训练信号
2. LF-derived semantic supervision
3. teacher-forced team skill persistence
```

### 5.1 Teacher-Forced Persistence

训练时，如果 batch 中存在 `skill_flag`，我们用 LF pseudo boundary 来决定是否更新 team skill：

```text
if t == 0:
    c_current = team_skill_t
elif skill_flag_t == 1:
    c_current = team_skill_t
else:
    c_current = c_current
```

也就是说：

```text
team skill 更新是 sparse 的；
team skill 使用是 dense 的；
segment 内所有 timestep 的 action loss 都会通过 decoder 回传到 held team skill。
```

当前实现位置：

```text
src/learners/multi_task/hissd_learner.py
  train_vae
```

当 `semantic_persistent_team_skill=True` 时，`train_vae` 会逐 timestep 计算 planner candidate，使用 `skill_flag` 更新或保持 `team_skill`，然后把 held `team_skill` 传入 `forward_global_action`。

### 5.2 Semantic Planner Loss

Semantic loss 在 planner 训练中计算，包含三部分：

```text
L_boundary = BCE(boundary_logits_t, skill_flag_t)
L_skill    = CE(skill_logits_t, skill_id_t)
L_align    = 1 - cosine(semantic_pred_t, skill_embedding_t)
```

总语义 loss：

```text
L_semantic =
    semantic_boundary_coef * L_boundary
  + semantic_skill_coef    * L_skill
  + semantic_align_coef    * L_align
```

当前实现位置：

```text
src/learners/multi_task/hissd_learner.py
  _compute_semantic_planner_loss
```

其中 `skill_id` 和 `skill_embedding` 只作为 target，不会被拼进 policy input。

### 5.3 保留 HiSSD Planner Loss

当前方法保留原 HiSSD planner loss，原因是：

```text
原 HiSSD ablation 中 without planner 掉点明显；
planner loss 提供 transition/value-relevant representation learning；
LF 标签是弱监督，单靠 semantic CE 可能只学出分类器。
```

因此当前训练目标可以概括为：

```text
L_total =
    L_action_or_vae
  + L_value
  + L_HISSD_planner
  + lambda_boundary * L_boundary
  + lambda_skill    * L_skill
  + lambda_align    * L_align
  + lambda_ssl      * L_agent_contrastive
```

其中：

```text
semantic loss 主要约束 team-level skill；
contrastive / discriminator loss 主要约束 agent-level execution skill。
```

### 5.4 当前没有做的部分

当前第一版实现尚未加入：

```text
segment-balanced loss
segment-level dynamics prediction
option-level SMDP value backup
shuffled common skill negative
strict decentralized student planner
```

这些更适合作为后续 stage 或 ablation。

## 6. 执行和测试阶段逻辑

测试时没有 LF label，因此不能使用：

```text
skill_flag
skill_id
skill_embedding
```

执行阶段由模型自己预测 boundary：

```text
boundary_prob_t = sigmoid(boundary_logits_t)
```

若满足切换条件，则更新 team skill：

```text
switch = boundary_prob_t > semantic_boundary_threshold
```

同时支持持续时间约束：

```text
semantic_min_duration
semantic_max_duration
```

执行流程为：

```text
initialize current_team_skill = None
initialize duration = 0

for each timestep t:
  1. 用当前 observation 构造 agent inputs。
  2. Planner 产生 agent-wise planner embedding。
  3. Team aggregation 得到 H_t。
  4. Semantic planner 输出 boundary_logits_t 和 candidate team_skill_t。
  5. 若 t=0 或 boundary predictor 触发 switch：
       current_team_skill = candidate team_skill_t
       duration = 0
     否则：
       current_team_skill 保持不变
       duration += 1
  6. Discriminator / agent-level skill 每步更新。
  7. Decoder 使用 current_team_skill 和 agent-level skill 输出动作 Q。
  8. action selector 选择 primitive action。
```

当前实现位置：

```text
src/controllers/multi_task/mt_hissd_controller.py
  _semantic_switch_mask
  _update_team_skill_state
  forward
```

训练和测试的区别是：

```text
训练：
  如果 semantic_teacher_forcing=True 且 batch 有 skill_flag，
  使用 LF pseudo boundary 决定 switch。

测试：
  使用 learned boundary predictor 决定 switch，
  不读取 LF 字段。
```

## 7. 和原 HiSSD / c_step 的关系

原代码中的固定更新逻辑类似：

```python
if t % c_step == 0:
    update high-level skill
else:
    keep previous high-level skill
```

当前方法把它推广为：

```python
if semantic boundary triggers:
    update team skill
else:
    keep team skill
```

区别是：

```text
c_step:
  固定周期；
  无语义；
  由超参数决定 duration。

semantic segment skill:
  可变 duration；
  有 skill_id / embedding 监督；
  训练时由 LF pseudo boundary 引导；
  测试时由 learned boundary predictor 自主切换。
```

因此它不是简单替换 `c_step`，而是把 high-level skill update 从固定时间尺度改为语义时间尺度。

## 8. 当前关键配置

当前 HiSSD 配置中与方法相关的参数包括：

```yaml
semantic_skill_supervision: True
semantic_num_skills: 64
semantic_embedding_dim: 512
semantic_boundary_coef: 1.0
semantic_skill_coef: 1.0
semantic_align_coef: 0.1
semantic_boundary_skill_weight: 1.0

semantic_persistent_team_skill: True
team_skill_dim: 64
team_skill_aggregator: "mean"
semantic_boundary_threshold: 0.5
semantic_min_duration: 1
semantic_max_duration: 20
semantic_teacher_forcing: True
segment_balanced_loss: False
segment_planner_loss: False
```

训练默认参数已经调为：

```yaml
t_max: 35000
save_model_interval: 5000
use_tensorboard: True
batch_size: 32
buffer_size: 32
```

后台运行脚本：

```text
run_hissd_background.sh
```

脚本会使用当前 shell 环境中的 Python，因此在激活 conda 环境后可以直接运行：

```bash
bash run_hissd_background.sh
```

## 9. 方法一句话总结

```text
我们先用 Label Functions 为离线轨迹生成 team-level semantic segment weak labels，
再用这些 pseudo boundary / skill id / language embedding 监督 HiSSD planner 学习一个可变持续时间的 team-level skill；
训练时用 skill_flag teacher forcing 让 team skill 在 segment 内保持并真实进入 decoder，
测试时模型用 learned boundary predictor 自主决定何时切换 team skill，
同时保留 HiSSD 的 agent-level contrastive skill 来表达每个 agent 的局部微操差异。
```

## 10. 当前版本定位

当前版本可以称为：

```text
LF-guided persistent team semantic skill HiSSD
```

它完成了：

```text
LF weak semantic supervision -> team-level semantic planner -> persistent team skill -> decoder-conditioned execution
```

后续最自然的增强方向是：

```text
1. segment-balanced action / semantic loss
2. segment-level dynamics prediction
3. shuffled team skill negative loss
4. boundary F1@exact / @+-1 / @+-2 评估
5. decentralized student planner or communication assumption clarification
```
