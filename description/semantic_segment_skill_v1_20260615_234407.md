# 语义分段技能版 HiSSD 方法说明与实现要点

本文档基于当前 HiSSD 代码、LAST 和 VOMASD 的实现方式，重新梳理我们的方法应如何实现。核心结论是：**技能可以按语义分段持续使用，但模型训练和动作解码仍然应该保持每个 timestep 都有监督信号**。因此，本方法不是简单给 HiSSD 加一个语义辅助 loss，而是要让语义分段真正参与 high-level common skill 的采样、保持和 low-level controller 的输入。

相关参考：

- 原始 HiSSD：fixed `c_step` high-level common skill + task-specific skill controller
- LAST：每步判断是否切换 skill，未切换时沿用上一 skill，训练时 loss 仍覆盖所有有效 timestep
- VOMASD：offline 阶段用长度为 `c_step` 的滑动窗口编码 skill，执行时同一 skill 连续控制 `c_step` 步

## 1. 方法目标

我们希望把 LLM/LF 生成的语义分段结果用于 HiSSD 的 high-level planner，使 planner 学到具有语义含义和时间持续性的 common skill。

增强数据中包含：

```text
skill_flag       当前 timestep 是否为一个新语义 skill 段的起点
skill_id         当前 timestep 所属语义 skill 类别
skill_embedding  当前 timestep 所属语义 skill 的语言 embedding
```

注意：这些字段是监督信号，不应作为测试时 oracle 输入。

## 2. 输入形式：不使用未来轨迹作为在线 planner 输入

训练数据中当然可以看到完整轨迹，但在线测试未见任务时，agent 在时刻 `t` 只能看到当前观测和历史，不能看到未来一段 `t:t+c` 的 observation/action。

因此，我们的方法应采用如下输入约束：

```text
planner 输入：
  当前 obs_t / 历史 hidden_t / last action / previous skill

planner 输出：
  boundary_t
  candidate common skill c_t

controller 输入：
  obs_t
  current common skill c_current
  task-specific skill z_t
```

可以额外加入一个 segment/window encoder 作为 teacher，用离线轨迹段产生 skill target；但这个 encoder 只能用于训练监督或蒸馏，不能成为测试时 planner 的必要输入。

## 3. HiSSD 中的两个 skill 不能混淆

原始 HiSSD 图中有两类 skill：

```text
common skill c:
  由 high-level planner / coordination policy 产生
  负责跨任务共享的协同时间结构

task-specific skill z:
  由 task-specific skill encoder / discriminator 产生
  负责当前任务相关的动作执行细节
```

因此 low-level controller 并不是简单输入 `obs + high-level skill`，更准确是：

```text
pi_l(a_t | obs_t, c_current, z_t)
```

在当前代码中：

- `PlannerModel` / `last_out_h` 对应 high-level common skill 表示
- `Discriminator` / `discr_h` 对应 task-specific skill 表示
- `Decoder` 同时融合当前 observation embedding、common skill 表示和 task-specific skill 表示来输出动作 Q/logits

我们的语义分段主要应该作用于 **common skill 的更新和保持机制**，不应删除 task-specific skill 分支。

## 4. Skill 采样与持续机制

原始 HiSSD 使用固定 `c_step`：

```text
if t % c_step == 0:
  重新计算 common skill
else:
  沿用上一 common skill
```

我们的目标是改成语义边界控制：

```text
if boundary_t == 1:
  current_common_skill = candidate_common_skill_t
else:
  current_common_skill = current_common_skill
```

训练时可以先使用 teacher forcing：

```text
boundary_t = skill_flag_t
```

测试时再使用 planner 预测的 boundary：

```text
boundary_t = sigmoid(boundary_logits_t) > threshold
```

这样可以保留技能的持续时间，同时避免固定 `c_step` 带来的性能下降。

## 5. Loss 设计：skill 稀疏更新，loss 必须 dense

一个关键问题是：如果一条轨迹只被分成 5、6 段，是否只训练 5、6 次？

答案是不应该。LAST 和 VOMASD 都没有把训练信号压缩到少数 segment 起点上：

- LAST 将 skill embedding / switching point 展开到每个 timestep，动作和技能相关 loss 覆盖整条有效序列。
- VOMASD 用滑动窗口 `obs[t:t+c], action[t:t+c]`，所以长度 `T` 的轨迹产生约 `T-c` 个窗口，而不是只有 `T/c` 个样本。

因此我们也应采用：

```text
技能更新：segment-level / boundary-level
动作和值函数监督：timestep-level dense
```

推荐总 loss：

```text
L_total =
    L_action_dense
  + lambda_value    L_value_dense
  + lambda_boundary L_boundary_dense
  + lambda_skill    L_skill_segment_normalized
  + lambda_align    L_semantic_align_segment_normalized
  + lambda_dyn      L_segment_transition_optional
```

## 6. 各项 Loss 的具体含义

### 6.1 动作重构 / 控制 Loss

每个有效 timestep 都计算：

```text
L_action_dense =
  mean_t CE(pi_l(a_t | obs_t, c_current, z_t), a_t)
```

其中 `c_current` 在同一语义 segment 内保持不变，`z_t` 仍可每步由 task-specific 分支产生。

### 6.2 Boundary Loss

每个 timestep 都预测是否切换：

```text
L_boundary_dense =
  BCE(boundary_logits_t, skill_flag_t)
```

由于 boundary 正样本很稀疏，可以考虑：

- positive weight
- focal loss
- 对每条轨迹或每个 segment 做重加权

### 6.3 Skill Classification Loss

不要只在 segment 起点监督 skill id。更稳的做法是在 segment 内每个 timestep 都监督当前所属 skill，但按 segment 归一化，避免长 segment 权重过大：

```text
L_skill_segment_normalized =
  1 / N_seg * sum_seg [
    1 / len(seg) * sum_{t in seg} CE(skill_logits_t, skill_id_seg)
  ]
```

这等价于 dense 监督，但每个 segment 的贡献相对均衡。

### 6.4 Semantic Alignment Loss

语义 embedding 也应作为 target，而不是输入：

```text
L_align =
  1 - cosine(semantic_proj(h_t), skill_embedding_t)
```

同样建议按 segment 归一化：

```text
L_align_segment_normalized =
  1 / N_seg * sum_seg [
    1 / len(seg) * sum_{t in seg}
      (1 - cosine(pred_t, emb_seg))
  ]
```

### 6.5 Segment Transition Loss

这是可选的 Stage 2 内容。可以在 segment 边界上训练 high-level dynamics：

```text
f(h_start, c_seg) -> h_next_segment_start
```

但它只能作为附加 loss，不能替代 dense action/value loss。

## 7. 推荐训练流程

### Stage 1：语义分段监督 planner

目标：

- planner 学会预测 boundary
- planner 表示能区分 semantic skill id
- planner 表示能对齐语言 embedding
- low-level decoder 每步使用持续 common skill 重构动作

训练方式：

```text
for t in episode:
  h_t = planner(obs_t, history_t)
  boundary_logits_t, candidate_skill_t = planner_heads(h_t)

  if skill_flag_t == 1:
    current_common_skill = candidate_skill_t

  z_t = task_specific_encoder(obs_t, history_t, action_info_t)
  action_logits_t = decoder(obs_t, current_common_skill, z_t)

  accumulate dense losses
```

### Stage 2：预测边界 rollout

将 teacher forcing 的 `skill_flag_t` 逐步替换为 planner 预测：

```text
boundary_t = Bernoulli / threshold(sigmoid(boundary_logits_t))
```

可以采用 scheduled sampling，先混合真实边界和预测边界，降低训练和测试不一致。

### Stage 3：Segment-level value / dynamics

在 Stage 1 稳定后，再加入：

- segment-level transition prediction
- SMDP duration-aware value backup
- conservative option-level value regularization

这些属于高风险改动，不建议和 Stage 1 同时一次性重写。

## 8. 和当前旧实现的区别

旧的最小实现主要是：

```text
原 HiSSD loss
+ boundary auxiliary loss
+ skill classification auxiliary loss
+ semantic alignment auxiliary loss
```

但它的问题是：

1. `skill_flag` 没有真正控制 common skill 的更新。
2. segment 内没有显式沿用同一个 semantic common skill。
3. low-level decoder 的动作 loss 仍基本遵循原始 HiSSD 的 `c_step` 逻辑。
4. 分段结果只作为 auxiliary supervision，没有改变技能采样机制。

新的目标实现应该是：

```text
semantic boundary -> 控制 common skill update
semantic skill -> 作为 current_common_skill 的监督目标
current_common_skill -> segment 内持续输入 decoder
task-specific z_t -> 保留 HiSSD 原有分支
loss -> 每个 timestep dense 计算，按 segment 归一化 skill/semantic loss
```

## 9. 与 LAST / VOMASD 的关系

### LAST

LAST 的模型训练时处理整段序列，但在线决策时只使用到当前为止的前缀，并通过 causal mask 避免看未来。它每步预测是否切换 skill，如果不切换就沿用上一个 skill。

我们借鉴的是：

```text
每步判断 boundary
skill 跨 timestep 持续
loss 覆盖完整有效序列
```

而不是借鉴“用未来轨迹决定当前 skill”。

### VOMASD

VOMASD 的 offline skill discovery 使用长度为 `c_step` 的滑动窗口：

```text
obs[t:t+c], action[t:t+c] -> skill
```

执行时同一个 skill 连续控制 `c_step` 步。

我们可以借鉴其滑动窗口或 segment encoder 作为 teacher，但测试时 planner 仍必须是 causal 的。

## 10. 推荐实现改动位置

### `src/modules/agents/multi_task/hissd_agent.py`

需要改动：

- planner 输出 candidate common skill
- boundary head 输出 `boundary_logits`
- 增加 current common skill 的保持逻辑
- decoder 调用时传入持续的 `current_common_skill`

保留：

- `Discriminator` / task-specific skill 分支
- `Decoder` 中融合 `discr_h` 的逻辑

### `src/controllers/multi_task/mt_hissd_controller.py`

需要改动：

- episode rollout 中维护 `current_common_skill`
- 训练时支持 teacher forcing boundary
- 测试时支持 predicted boundary
- 不再只依赖固定 `t % c_step == 0`

### `src/learners/multi_task/hissd_learner.py`

需要改动：

- dense timestep action/value loss
- segment-normalized skill classification loss
- segment-normalized semantic alignment loss
- boundary BCE/focal loss
- 可选 scheduled sampling

### 数据接口

需要确保 batch 中包含：

```text
skill_flag:      [batch, T, 1] 或 [batch, T]
skill_id:        [batch, T, 1] 或 [batch, T]
skill_embedding: [batch, T, emb_dim]
```

如果 trajectory-level skill 标注对所有 agent 共享，则在计算 agent-level prediction 时可以：

```text
agent 维度取平均后对齐 trajectory label
```

或将 label broadcast 到 agent 维度后计算 loss。

## 11. 简化版伪代码

```python
current_common_skill = None

for t in range(T):
    planner_h = planner(obs_t, planner_hidden)
    boundary_logits, skill_logits, semantic_pred = planner_aux(planner_h)
    candidate_common_skill = skill_projection(planner_h)

    if training:
        switch = skill_flag_t
    else:
        switch = sigmoid(boundary_logits) > boundary_threshold

    if t == 0 or switch:
        current_common_skill = candidate_common_skill

    task_specific_z = task_specific_encoder(obs_t, history_t, action_info_t)
    action_logits = decoder(obs_t, current_common_skill, task_specific_z)

    L_action += CE(action_logits, action_t)
    L_boundary += BCE(boundary_logits, skill_flag_t)
    L_skill += CE(skill_logits, skill_id_t)
    L_align += 1 - cosine(semantic_pred, skill_embedding_t)
```

实际实现时，`L_skill` 和 `L_align` 应再做 segment-level normalization。

## 12. 当前优先级

建议优先完成：

1. 用 `skill_flag` teacher forcing 控制 common skill 的更新和保持。
2. 保留 task-specific skill 分支，让 decoder 输入变成 `obs_t + current_common_skill + z_t`。
3. 将 action loss、boundary loss、skill loss、semantic alignment loss 全部改成 dense timestep 计算。
4. 对 skill/semantic loss 做 segment-normalized 聚合。
5. 再考虑 predicted boundary rollout 和 SMDP value。

这样方法才真正从“HiSSD + 语义辅助监督”变成“语义分段时间扩展 skill 的 HiSSD”。
