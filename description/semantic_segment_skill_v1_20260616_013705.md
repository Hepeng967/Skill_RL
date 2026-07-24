# 语义分段时间扩展技能方法 v1

本文档基于当前 HiSSD 代码、语义分段数据、以及对 LAST/VOMASD/HiSSD 方法差异的重新审视，给出一版更适合 **离线多智能体迁移任务** 的方法定义。

核心目标不是复刻 LAST，也不是只给 HiSSD 加语义辅助 loss，而是让 HiSSD 中跨任务共享的 common skill 从 **step-wise inference** 变成具有明确持续时间的 **semantic segment-level persistent common skill**。

核心原则：

```text
语义边界定义高层技能段；
common skill 只在技能段起点采样；
segment 内 common skill 保持不变；
low-level controller 每个 primitive timestep 执行动作；
动作/value 训练信号覆盖整个 segment。
```

## 1. 修正后的方法定位

原始 HiSSD 的 high-level planner 在每个 timestep 根据当前观测推断 common skill：

```text
c_t^{1:K} <- pi_h(o_t^{1:K})
```

这里的 common 主要表示 **跨任务共享的协作知识**，并不意味着全队共享一个完全相同的 latent vector。HiSSD 中每个 agent 都有自己的 common skill 表示：

```text
c_t^{1:K} = {c_t^1, ..., c_t^K}
```

低层 controller 使用：

```text
a_t^i ~ pi_l(a^i | o_t^i, c_t^i, z_t^i)
```

因此，我们和原始 HiSSD 的关键区别不是“把固定 `c_step` 改成语义边界”。更准确地说：

```text
原始 HiSSD:
  common skill 是 step-wise inference，没有显式 duration / termination。

我们的语义分段版 HiSSD:
  common skill 在语义 segment 起点采样，
  并在整个 segment 内 hard held fixed。
```

如果当前代码实现里存在 `c_step` 逻辑，应称为 **当前固定间隔实现**，而不是原始 HiSSD 方法本身。

## 2. 语义分段数据的角色

增强数据提供：

```text
skill_flag_t       LF/LLM 生成的 pseudo boundary
skill_id_t         当前 timestep 所属语义技能类别
skill_embedding_t  当前语义技能的语言 embedding
```

这些标签不是真实环境给出的 ground truth，而是 weak semantic supervision。因此文档和论文中应避免写：

```text
ground-truth boundary
```

更准确的说法是：

```text
LF-derived pseudo boundary
semantic boundary annotation
weak boundary supervision
```

语义标签 `y_m` 是 team-level 的阶段描述，例如：

```text
focus_fire
move_together
retreat
spread
```

但该语义阶段下，每个 agent 的 common skill 表示可以不同。

## 3. 技能定义：Team-Level Semantic Stage + Agent-Wise Persistent Common Skill

给定语义 segment：

```text
S_m = [b_m, e_m]
```

其中 `b_m` 是 pseudo boundary 起点。

我们定义：

```text
y_m:      team-level semantic skill label
c_m^i:    agent i 在 segment m 中使用的 persistent common skill
z_t^i:    agent i 在 timestep t 的 task-specific skill
rho_m,t:  segment 内 phase / elapsed-time encoding
```

低层动作模型为：

```text
a_t^i ~ pi_l(
  a^i | tau_t^i, c_m^i, z_t^i, rho_m,t
),  t in [b_m, e_m]
```

其中：

- `tau_t^i` 是 agent `i` 的局部历史或当前 observation + last action。
- `c_m^i` 在整个 segment `S_m` 内保持不变。
- `z_t^i` 可以每个 timestep 更新，保留 HiSSD 的 task-specific adaptation。
- `rho_m,t` 表示技能执行到 segment 内的哪个阶段，例如 elapsed step 或 normalized phase。

这样可以同时表达：

```text
全队处于同一个语义阶段 y_m；
不同 agent 在该阶段下有不同 common latent c_m^i；
同一 agent 在 segment 内保持同一个 common skill；
task-specific skill 仍逐步适配局部状态。
```

## 4. Persistent Common Skill 的采样与保持

在训练阶段，对每个 segment 起点：

```text
c_m^{1:K} = Planner(tau_{b_m}^{1:K})
```

之后在整个 segment 内保持：

```text
c_t^i = c_m^i,  t in [b_m, e_m]
```

即：

```text
if t == b_m:
  sample c_m^{1:K}
else:
  keep c_m^{1:K}
```

这是真正的 variable-duration hard skill persistence。

注意：planner 可以在每个 timestep 都输出候选 skill 和 boundary logits，用于训练 boundary predictor 或一致性约束；但输入 low-level decoder 的是 `current_common_skill`，只有发生 boundary 时才更新。

## 5. 训练信号为什么仍然足够 dense

虽然 common skill 只在 segment 起点采样一次，但它参与 segment 内所有 timestep 的动作解码。

对 segment `S_m`：

```text
c_m^{1:K} = Planner(tau_{b_m}^{1:K})
```

动作损失为：

```text
L_action(S_m)
  = sum_{t=b_m}^{e_m} sum_i
      -log pi_l(a_t^i | tau_t^i, c_m^i, z_t^i, rho_m,t)
```

因此：

```text
skill 采样是 sparse 的；
skill 使用是持续的；
action/value supervision 是 dense 的；
segment 内所有 timestep 的损失都会回传到 c_m^{1:K}。
```

为避免长 segment 主导训练，推荐使用 segment-balanced aggregation：

```text
L_action =
  1 / M * sum_m [
    1 / |S_m| * sum_{t in S_m} sum_i ell_t^i
  ]
```

也可以同时报告 timestep-balanced 结果作为补充。

## 6. Common Skill 的语义结构

如果只在连续 latent `c_m^i` 上接一个 skill classification head，reviewer 可能会质疑语义监督只是 auxiliary，真正控制变量仍是不受约束的连续表示。

因此推荐将 common skill 设计为：

```text
y_m ~ p_theta(y | tau_{b_m}^{1:K})
c_m^i = E(y_m) + r_theta(tau_{b_m}^i, y_m)
```

其中：

- `y_m` 是离散语义技能类别。
- `E(y_m)` 是语义技能 prototype / embedding。
- `r_theta` 是 agent-wise residual，允许同一个语义技能在不同 agent、不同状态下产生个体化 common skill。

这样可以避免两个极端：

```text
只用离散 y_m:
  表达能力不足，所有 focus_fire 都过于相似。

只用连续 c_m:
  语义监督可能变成旁路 auxiliary，技能本体不够清楚。
```

实际实现中第一版可以简化为：

```text
c_m^i = Planner_i(tau_{b_m}^i)
SkillCls(mean_i c_m^i) -> y_m
SemanticProj(mean_i c_m^i) -> skill_embedding_m
```

但文档中应明确：语义 head 监督的是 **实际输入 decoder 的 persistent common skill 表示**，而不是与控制无关的旁路 hidden。

## 7. Boundary / Termination 建模

测试时没有 `skill_flag`，因此需要学习 termination / boundary predictor。

由于我们是多智能体 CTDE setting，必须明确 boundary 是 per-agent 还是 team-synchronized。

### 7.1 推荐第一版：Team-Synchronized Pseudo Boundary

第一版建议采用 team-synchronized high-level boundary：

```text
beta_t = BoundaryHead(aggregate_i h_t^i, aggregate_i c_prev^i)
```

如果：

```text
beta_t = 1
```

则全队同步更新 common skill：

```text
c_new^{1:K} = Planner(tau_t^{1:K})
```

这种设定最符合我们的语义分段数据，因为 `skill_flag_t` 本身是 team-level pseudo boundary。

需要在论文中说明：

```text
高层 boundary 在 CTDE 框架下训练；
执行时可以通过 centralized evaluator、leader signal、或 1-bit team switch signal 实现同步。
```

如果要求严格 decentralized execution，则需要改成 per-agent boundary 或增加通信假设。

### 7.2 可选路线：Per-Agent Boundary + Consistency

若希望更符合 decentralized execution：

```text
beta_t^i = BoundaryHead_i(tau_t^i, c_prev^i)
```

每个 agent 独立终止自己的 common skill。

但这会破坏严格 team segment，因此需要一致性约束：

```text
L_boundary_cons =
  sum_{i != j} || beta_t^i - beta_t^j ||^2
```

当前第一版不建议从这里开始，除非实验环境明确要求无通信 decentralized execution。

## 8. Boundary Loss：Pseudo Label 与 Duration Likelihood

由于 `skill_flag` 是 weak pseudo-boundary，boundary loss 不应被描述成 ground-truth BCE。

基础形式：

```text
L_boundary =
  - sum_t w_t [
      b_tilde_t log beta_t
    + (1 - b_tilde_t) log(1 - beta_t)
  ]
```

其中：

- `b_tilde_t` 是 LF/LLM pseudo boundary。
- `w_t` 是边界置信度或样本权重。

更符合 option duration 的形式是 termination likelihood：

```text
L_term =
  - sum_m w_m [
      sum_{t=b_m}^{e_m-1} log(1 - beta_t)
      + log beta_{e_m}
  ]
```

含义：

```text
segment 内持续；
segment 末端终止。
```

如果标注方式是“下一个 segment 起点为 1”，也可等价地把 `beta_{b_{m+1}}` 当作终止/切换事件。

评估时不要只看 exact boundary F1，还应报告：

```text
Boundary-F1@exact
Boundary-F1@+-1
Boundary-F1@+-2
avg predicted duration
avg pseudo duration
```

因为语义边界差 1-2 个 timestep 通常不应被视作完全错误。

## 9. Forward Predictor / Planner Dynamics 的修正

原始 HiSSD 的 forward predictor 使用当前 timestep 的 common skills 预测下一状态：

```text
s'_{t+1} = f_phi(c_t^{1:K})
```

这依赖 `c_t` 每步变化，能够携带当前一步的动态信息。

但在我们的 persistent skill 中：

```text
c_t^{1:K} = c_m^{1:K},  t in [b_m, e_m]
```

如果仍用：

```text
s'_{t+1} = f_phi(c_m^{1:K})
```

同一个 `c_m` 在 segment 内每一步都会预测近似相同的下一状态，和真实状态不断变化冲突。

因此不能简单声称“完全保留 HiSSD 原 forward predictor，只改变 skill duration”。

推荐改成 segment-level dynamics：

```text
s_{e_m+1}' =
  F_phi(s_{b_m}, c_m^{1:K}, d_m)
```

其中：

```text
d_m = e_m - b_m + 1
```

这更符合 temporally extended skill 的含义：`c_m` 描述从 segment 起点到 segment 终点的整体状态变化。

如果第一版不实现 segment-level dynamics，可以先禁用或弱化原 forward-prediction loss，只保留 action/value 训练和语义分段监督；否则原 forward loss 会和 persistent skill 的定义冲突。

可选替代方案是 state-conditioned one-step dynamics：

```text
s'_{t+1} =
  f_phi(s_t, c_m^{1:K}, rho_m,t)
```

其中 `rho_m,t` 是 segment 内 phase。这个形式也成立，但论文故事不如 segment-level dynamics 清晰。

## 10. 防止 Low-Level Decoder 忽略 Common Skill

dense action loss 是必要的，但还不够。

因为 decoder 同时看到：

```text
tau_t^i, z_t^i
```

它可能完全忽略 persistent common skill `c_m^i`，仅靠局部 observation 和 task-specific skill 重构动作。

因此需要至少加入一种机制，证明 common skill 被使用。

推荐选项：

### 10.1 Shuffled Common Skill Negative

将当前 segment 的 common skill 替换为其他 segment 的 common skill：

```text
c_m^i -> c_neg^i
```

要求真实 common skill 的动作 likelihood 更高：

```text
L_neg =
  max(0, margin
    - log pi(a | tau, c_m, z)
    + log pi(a | tau, c_neg, z)
  )
```

### 10.2 Skill Dropout

训练时部分 batch 降低 `z_t` 或局部历史的信息量，让 decoder 更依赖 `c_m`。

注意 dropout 不能破坏动作可用性，建议只作为小概率 regularization。

### 10.3 Mutual Information / Semantic Prototype

鼓励 segment 动作序列能预测 `y_m` 或 `c_m`：

```text
I(c_m; a_{b_m:e_m} | tau_{b_m:e_m})
```

第一版更推荐实现 shuffled common skill negative，因为它最直接、代码改动也相对可控。

必须报告消融：

```text
w/o common skill
shuffled common skill at test
w/o semantic supervision
w/o boundary predictor
```

否则即使 action reconstruction 很好，也无法证明 persistent common skill 真正发挥作用。

## 11. 训练目标

总目标：

```text
L_total =
    L_action
  + lambda_value L_value
  + lambda_cls   L_skill_cls
  + lambda_sem   L_semantic_align
  + lambda_term  L_termination
  + lambda_dyn   L_segment_dynamics
  + lambda_neg   L_shuffled_skill_negative
```

### 11.1 Action Loss

```text
L_action =
  1 / M * sum_m [
    1 / |S_m| * sum_{t in S_m} sum_i
      -log pi_l(a_t^i | tau_t^i, c_m^i, z_t^i, rho_m,t)
  ]
```

### 11.2 Skill Classification

```text
L_skill_cls =
  1 / M * sum_m
    CE(SkillCls(pool_i c_m^i), y_m)
```

其中 `pool_i` 可以是 mean pooling 或 attention pooling。

### 11.3 Semantic Alignment

```text
L_semantic_align =
  1 / M * sum_m
    [1 - cosine(SemanticProj(pool_i c_m^i), e_m)]
```

其中 `e_m` 是语义 segment 的 language embedding。

### 11.4 Termination Loss

使用第 8 节的 pseudo-boundary weighted BCE 或 duration likelihood。

### 11.5 Segment Dynamics

推荐：

```text
L_segment_dynamics =
  || F_phi(s_{b_m}, c_m^{1:K}, d_m) - s_{e_m+1} ||^2
```

若第一版暂不实现，则明确标为 optional Stage 2，并避免继续使用与 persistent skill 冲突的一步 predictor loss。

## 12. 训练与测试流程

### 12.1 训练

```text
for each episode:
  construct semantic segments from pseudo boundaries

  for each segment S_m = [b_m, e_m]:
    c_m^{1:K} = Planner(tau_{b_m}^{1:K})

    for t in [b_m, e_m]:
      z_t^{1:K} = TaskSpecificEncoder(tau_t^{1:K})
      rho_m,t = phase(t, b_m, e_m)
      action_logits_t = Decoder(tau_t, c_m, z_t, rho_m,t)

      accumulate action/value losses

    accumulate semantic skill losses on c_m
    accumulate termination loss
    accumulate optional segment dynamics / negative losses
```

### 12.2 测试

测试时不能使用 `skill_flag` 或 `skill_embedding`。

```text
initialize current_common_skill at t=0

for each timestep t:
  beta_t = BoundaryHead(...)

  if beta_t indicates switch:
    current_common_skill = Planner(tau_t)

  z_t = TaskSpecificEncoder(tau_t)
  a_t = Decoder(tau_t, current_common_skill, z_t, rho)
```

如果第一版的 boundary predictor 不稳定，可以同时报告一个 fallback：

```text
fixed average duration baseline
```

但主方法应使用 learned boundary predictor。

## 13. 与 LAST / VOMASD 的关系

我们不照搬 LAST 的 posterior-prior 框架，原因是 LAST 是单智能体长任务，而我们是离线多智能体迁移。

我们借鉴 LAST 的只有：

```text
skill has duration；
switch variable decides whether to resample；
if not switch, skill is held fixed。
```

VOMASD 的固定 `H` 步执行说明 duration skill 通常是 high-level 低频采样、low-level 高频执行。但我们的 duration 由语义 pseudo boundary 学习，而不是固定 `H`。

## 14. 推荐代码改动优先级

### Stage 1：Persistent Common Skill + Dense Action Loss

1. 根据 `skill_flag` 构建 semantic segments。
2. segment 起点采样 `c_m^{1:K}`。
3. segment 内 decoder 使用同一个 `c_m^{1:K}`。
4. action loss 覆盖 segment 内所有 timestep。
5. skill classification / semantic alignment 作用在实际 decoder 使用的 `c_m` 上。

### Stage 2：Boundary Predictor

1. 增加 team-level termination head。
2. 使用 weighted pseudo-boundary loss 或 duration likelihood。
3. 测试时使用 predicted boundary hard switch。
4. 报告 Boundary-F1@exact / @+-1 / @+-2。

### Stage 3：Segment Dynamics

1. 禁用或替换原始 one-step forward predictor。
2. 增加 segment-level dynamics：

```text
F_phi(s_{b_m}, c_m, d_m) -> s_{e_m+1}
```

### Stage 4：防止 Skill 被忽略

1. 加 shuffled common skill negative。
2. 加 w/o common skill 和 shuffled common skill 消融。
3. 可选 skill dropout / MI regularization。

## 15. 方法一句话概括

本文方法可以概括为：

```text
Semantic pseudo-boundary guided variable-duration common skill learning
for offline multi-agent transfer.
```

更具体地说：

```text
LF/LLM 语义分段提供 team-level pseudo boundary 和 semantic skill label；
planner 在 segment 起点为每个 agent 生成 agent-wise persistent common skill；
该 common skill 在整个 segment 内保持不变；
task-specific skill 仍每步适应局部状态；
decoder 在每个 primitive timestep 执行动作并提供 dense 训练信号；
测试时由 learned termination predictor 决定何时 hard switch。
```

这版方法的关键贡献是把 HiSSD 的 step-wise common skill 改造成由语义伪边界指导的 variable-duration persistent common skill，同时保留多智能体任务中必要的 agent-wise 个体化表示和 dense low-level learning signal。
