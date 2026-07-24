# 离线多任务 MARL 中的语义时间扩展技能学习方法设计

## 1. 研究背景

离线多任务多智能体强化学习希望从多个源任务收集到的固定数据集中学习协作策略，并在没有额外交互的情况下泛化到未见任务。ODIS、HiSSD、SD-CQL 等方法都在这个设定下研究如何从离线多任务数据中学习可复用的技能或表示。

但是，现有大多数离线多任务 MARL 技能学习方法仍然是 step-wise 的。以 HiSSD 为例，它的 high-level planner 根据当前 local observation 生成 common skill，并通过 forward prediction 和 value-aware objective 让这个 common skill 包含有用的 temporal transition information。这个设计能学到有用的 latent representation，但这个 skill 本质上仍然和每个 timestep 或固定长度 `c_step` 绑定。

这和传统 hierarchical RL / options 中的技能概念不同。在 options framework 中，高层 policy 选择一个 option，这个 option 会持续执行多个 low-level steps，直到 termination condition 触发。很多有意义的协作行为，比如 focus fire、regroup、advance、retreat、hit-and-run，本质上都是持续一段时间的行为，而不是每一步重新独立选择的动作辅助变量。

在单智能体 language-guided skill discovery 中，LAST 这类方法使用 LLM 对 demonstration trajectory 做初始分段，然后让模型从这些分段监督中学习 temporal latent skill structure。LAST 对我们最重要的启发不是“使用 LLM 本身”，而是它区分了两个角色：

- LLM/language 提供 trajectory-level segmentation supervision。
- 执行时模型必须自己根据 observation/history 推断 skill 和 switching point。

这个区别对我们非常关键。因为在 SMAC 这类 MARL 环境里，原始 observation/action/state 都是低层数值向量，LLM 很难直接理解整个轨迹并做可靠分段。所以我们不是直接让 LLM 看原始轨迹，而是通过迭代 labeling functions 的方式，为离线轨迹生成弱语义监督。

## 2. 研究动机

我们的目标是：在离线多任务 MARL 中学习语义可解释、可变持续时间、时间扩展的协作技能。

现有方法的问题在于，虽然它们能学习有用的 latent skill 或 representation，但这些 latent 通常没有被显式约束为：

1. **语义化**：能够对应人类可理解的协作行为。
2. **时间扩展**：能够持续多个 low-level timesteps。
3. **可变持续时间**：由模型学习何时终止，而不是固定 `c_step`。
4. **测试时可自主推断**：未见任务上不能依赖 LF/LLM label 或 skill embedding。

我们增强后的数据集中，每个 timestep 有三个弱监督信号：

- `skill_id_t`：由 labeling functions 给出的语义技能标签。
- `skill_flag_t`：当前 timestep 是否是一个新技能片段的起点。
- `skill_embedding_t`：技能名称对应的语言 embedding。

这些信号只能作为训练监督，不能作为执行时输入。否则模型会在训练时依赖语义 oracle，而在未见任务测试时无法获得这些输入，导致严重的 train-test mismatch。

## 3. 问题定义

我们考虑离线多任务 cooperative MARL。每条轨迹为：

```text
tau = (s_1, o_1^{1:K}, a_1^{1:K}, r_1, ..., s_T, o_T^{1:K}, a_T^{1:K}, r_T)
```

其中：

- `s_t` 是 global state。
- `o_t^i` 是第 `i` 个 agent 的 local observation。
- `a_t^i` 是第 `i` 个 agent 的 primitive action。
- `K` 是 agent 数量。

增强数据还提供弱分段标注：

```text
y_t: semantic skill id
f_t: skill boundary flag
e_t: semantic skill embedding
```

根据 `skill_flag` 可以把轨迹切成若干 segment：

```text
segment m = [t_m, t_{m+1})
d_m = t_{m+1} - t_m
y_m = y_{t_m}
e_m = e_{t_m}
R_m = sum_{j=0}^{d_m-1} gamma^j r_{t_m+j}
```

模型需要学习一个 high-level planner，使其只根据 causal local history 推断技能：

```text
h_t^i = Enc(o_{1:t}^i, a_{1:t-1}^i, id_i)
```

测试时不允许使用 `skill_id`、`skill_flag`、`skill_embedding`。

## 4. 方法总览

我们的方法是在 HiSSD 风格的 offline multi-task MARL 框架上，引入 segment-aware hierarchical skill learning。

整体包含三个部分：

1. **语义高层 Planner**
2. **任务特定低层 Skill Executor**
3. **Segment-level 辅助预测器**

整体训练流程为：

```text
Offline trajectories
    -> LF/LLM-assisted weak semantic segmentation
    -> segment labels: skill_id, skill_flag, skill_embedding
    -> high-level planner learns boundary and skill inference
    -> low-level executor learns action/value under inferred skills
    -> optional segment-level dynamics and option-value learning
```

核心原则是：

```text
语义标签只在训练时引导 skill discovery；
测试时 learned planner 必须仅根据 observation/history 自主推断 skill。
```

## 5. 高层 Planner

### 5.1 输入

高层 planner 的输入应该是 causal 且 decentralized 的：

```text
input: h_t^i
```

其中 `h_t^i` 来自 agent `i` 的 observation history、previous action 和 agent id。

在 centralized training 中，辅助 critic 或 predictor 可以使用 global state `s_t`。但是 planner actor 本身不能依赖未来信息，也不能依赖语义标签。

### 5.2 输出

planner 输出：

```text
b_t^i = P(switch skill | h_t^i)
p_t^i = P(common semantic skill | h_t^i)
z_t^i = latent executable skill representation
```

为了避免符号混淆，我们区分每步输出的候选分布和真正用于执行的持续技能：

```text
p_t^i: planner 每个 timestep 输出的候选 skill distribution
\bar{c}_t^i: 真正被 executor 使用的持续 skill identity
z_t^i: 由 h_t^i 和 \bar{c}_t^i 生成的 task-specific executable latent
```

技能持续机制为：

```text
if b_t^i = 1:
    \bar{c}_t^i = sample or argmax p_t^i
else:
    \bar{c}_t^i = \bar{c}_{t-1}^i

z_t^i = g(h_t^i, \bar{c}_t^i, task/entity context)
```

也就是说，planner 每一步都可以评估是否要切换以及当前候选 skill 分布，但 semantic option identity 只有在 boundary 处才真正更新。持续技能 `\bar{c}_t^i` 可以在一个 segment 内保持不变；但每一步的 executable latent representation `z_t^i` 可以随着当前 observation 和 hidden state 变化。

这一点很重要：固定的是语义意图，而不是每个 timestep 的 latent vector。

### 5.3 和 HiSSD 的关系

HiSSD 的 high-level common skill 可以理解为从 observation 中提取的 latent code，并通过 forward prediction 和 value-aware objective 让它包含 transition-predictive 和 value-relevant 信息。

我们对 HiSSD 的扩展是：

1. skill 在 learned boundary 处切换，而不是每一步或固定 `c_step` 切换。
2. skill 受到语义 segment label 的监督，但这些 label 不作为 policy input。

HiSSD 的 one-step forward prediction 更偏向 step-level representation。我们的目标是 temporally extended skill，因此更适合 segment-level 或 representation-level transition prediction。

## 6. 高层 Planner 的 Loss

### 6.1 Boundary Prediction Loss

```text
L_boundary = BCE(b_t, skill_flag_t)
```

作用：

- 监督 planner 学会什么时候开始一个新技能。
- 把 LAST 风格的 trajectory segmentation supervision 迁移到 MARL。
- 用 learned variable-duration switching 替代固定 `c_step`。

潜在问题：

- LF 产生的 boundary 可能有噪声。
- 如果这个 loss 权重太大，模型可能过拟合 LF 的错误分段。

缓解方式：

- 把 boundary label 当作 weak supervision。
- 因为 boundary timestep 很少，需要做 class balancing。
- 搭配较小的 duration regularization。

### 6.2 Semantic Skill Classification Loss

```text
L_skill = CE(p_t, skill_id_t)
```

作用：

- 让 planner 预测出的 skill 具备语义可识别性。
- 让 latent skill space 对齐 LF 定义的协作行为。

潜在问题：

- 同一个语义技能在不同任务中的 dynamics 可能不同。

缓解方式：

- `L_skill` 只监督 semantic identity，不要求它独自解释全部 dynamics。
- task-specific executor 和 dynamics predictor 应该同时条件化 state、task/entity context。

实现细节：

planner 每个 timestep 都输出 `p_t`，但真正的持续技能 `\bar{c}_t` 只在 boundary 处更新。因此 skill classification 有两种设计：

```text
Dense supervision:
    CE(p_t, skill_id_t), 对所有有效 timestep 计算

Boundary-weighted supervision:
    weight_t * CE(p_t, skill_id_t)
    weight_t = 1 + alpha * skill_flag_t
```

第一版建议使用 boundary-weighted supervision。这样既有每步密集训练信号，又会更强调真正发生技能切换、需要重新选择 skill 的 timestep。

### 6.3 Semantic Embedding Alignment Loss

```text
L_sem = 1 - cosine(W z_t, skill_embedding_t)
```

也可以使用 contrastive 版本：

```text
L_sem_contrastive = InfoNCE(W z_t, skill_embedding_t)
```

作用：

- 把 latent skill anchor 到语言语义空间。
- 避免模型学到纯 task-specific、不可解释的 latent code。

重要限制：

- `skill_embedding_t` 只能用于 loss。
- 它不能作为 planner 或 executor 的输入。

这个 loss 可以作用在持续技能 `\bar{c}_t` 的 projection 上，也可以作用在 `z_t` 的 projection 上。如果作用在 `z_t` 上，它的含义是语义对齐，而不是要求同一个 segment 内的 `z_t` 完全不变。

### 6.4 Segment Consistency Loss

不建议使用简单的：

```text
||z_t - z_{t+1}||^2
```

因为 `z_t` 应该随着 observation 变化。更合理的是保持语义身份一致：

```text
L_consistency = CE(p_t, y_m), for t in segment m
```

或者：

```text
L_consistency = variance(pool(W z_t over segment m))
```

作用：

- 保证一个 segment 内的 semantic identity 稳定。
- 但不强制 executable latent vector 每一步完全相同。

### 6.6 训练时的技能持续机制和 Loss 计算

因为 `\bar{c}_t` 依赖离散的 boundary decision，如果一开始就完全使用预测的 `b_t` 和 `p_t` 来构造持续技能，low-level executor 会非常不稳定。因此建议分阶段训练。

Stage 1 使用 teacher-forced persistence：

```text
if skill_flag_t = 1:
    \bar{c}_t = ground-truth skill_id_t
else:
    \bar{c}_t = \bar{c}_{t-1}
z_t = g(h_t, \bar{c}_t)
```

这样 low-level executor 可以先学会“给定正确且持续的语义技能时如何执行”。

Stage 2 使用 mixed / scheduled persistence：

```text
with probability rho:
    使用 predicted b_t 和 p_t 更新 \bar{c}_t
otherwise:
    使用 ground-truth skill_flag_t 和 skill_id_t
```

Stage 3 使用 predicted persistence：

```text
if predicted b_t = 1:
    \bar{c}_t = sample or argmax p_t
else:
    \bar{c}_t = \bar{c}_{t-1}
```

不同 loss 使用不同变量：

```text
L_boundary: b_t 对齐 skill_flag_t
L_skill: p_t 对齐 skill_id_t
L_sem: projection(\bar{c}_t or z_t) 对齐 skill_embedding_t
L_low_bc: action decoder 使用 z_t = g(h_t, \bar{c}_t)
L_seg_pred: segment 起点的 \bar{c}_{t_m} 或 pooled z_t 预测 segment outcome
L_option_td: segment 起点的 \bar{c}_{t_m} 定义 SMDP option
```

这样既保留了时间持续性，又可以利用每个 timestep 的密集监督信号。

### 6.5 Duration / MDL-Style Regularization

```text
L_duration = penalty(short segments or excessive switches)
```

作用：

- 防止模型退化成每一步都切换 skill。
- 鼓励可复用的 temporally extended skills。

和 LAST 的关系：

- LAST 使用 MDL-inspired objective 来平衡 compression 和 reusability。
- 我们初始版本可以使用更简单的 boundary frequency penalty。

潜在冲突：

- `L_duration` 可能和 `L_boundary` 冲突，因为 LF 可能标出真实但很短的 segment。

缓解方式：

- 该项权重保持较小。
- 只惩罚 predicted boundary 的过度切分。
- 或者只惩罚明显的一步切分。

## 7. Segment-Level Dynamics Objective

### 7.1 为什么不直接预测原始 `s_end`

直观目标是：

```text
q(s_end | s_start, c_segment, duration)
```

但在 SMAC 中，直接预测完整 raw global state 有几个问题：

- global state 维度高，包含很多和 skill 无关的细节。
- 不同 task 的 agent/enemy 数量不同。
- 同一个语义技能在不同任务中会导致不同的 state transition。

因此，更现实的目标是 representation-level segment prediction：

```text
e_start = StateEnc(s_start)
e_end = StateEnc(s_end)
q_phi(e_end | e_start, c_segment, duration, task/entity context)
```

loss 为：

```text
L_seg_pred = || q_phi(e_start, c_segment, duration) - stopgrad(e_end) ||^2
```

### 7.2 作用

这个目标是 HiSSD forward predictor 的 segment-level 对应版本。

它让 high-level skill 包含：

- 环境随时间变化的预测信息。
- 多智能体协作行为在一个 segment 内产生的整体效果。
- 语义 skill identity 和真实状态变化之间的关系。

### 7.3 为什么可实现

因为增强数据已经有 segment boundary。对于每个 segment，可以构造：

```text
s_start = s_{t_m}
s_end = s_{t_{m+1}}
d = t_{m+1} - t_m
c = planner latent or skill distribution at t_m
```

该 predictor 只是训练时辅助模块，不需要环境交互，也不直接参与执行。

### 7.4 推荐初始版本

第一版不要预测完整 raw state。更推荐：

1. 预测 encoded global state representation。
2. 预测关键 state delta，比如敌我血量变化、死亡数、距离变化。
3. 预测 segment summary statistics，比如 total reward、dead enemies、dead allies、average distance change。

这样目标更稳定，也更可解释。

## 8. 基于 SMDP 的 Planner Value Objective

### 8.1 理论基础

对于一个持续 `d` 步的 option，semi-MDP Bellman target 是：

```text
Q(s_t, c_t) = R_{t:t+d} + gamma^d max_c Q(s_{t+d}, c)
```

其中：

```text
R_{t:t+d} = sum_{j=0}^{d-1} gamma^j r_{t+j}
```

这个形式来自 options / semi-MDP reinforcement learning。

因此，我们的 high-level planner 的 value loss 应该用 SMDP/options 视角来解释。一旦 planner 预测出的语义技能会持续多个 primitive steps，它做的就不再是单步决策，而是在选择一个 temporally extended option。这个 option 执行一段时间，获得这段时间内的折扣累计回报，然后在 option boundary 到达的新状态上继续 bootstrap。

在我们的增强数据中，每个 segment 都可以自然构造一个 SMDP transition：

```text
(s_start, c_segment, d, R_segment, s_end)
```

其中：

```text
s_start = s_{t_m}
s_end = s_{t_{m+1}}
d = t_{m+1} - t_m
R_segment = sum_{j=0}^{d-1} gamma^j r_{t_m+j}
```

### 8.2 Offline MARL 中的风险

在 offline MARL 中，直接使用：

```text
max_c Q(s_{t+d}, c)
```

可能会选择离线数据中没有出现过的 skill，导致 OOD overestimation。

### 8.3 Planner Value 的保守可实现目标

更稳的目标是 behavior-constrained 或 expectation-based backup：

```text
target = R_m + gamma^{d_m} E_{c' ~ pi_h(. | h_end)} Q_target(s_end, c')
```

也可以加入 CQL 风格的 conservative penalty：

```text
L_cql = logsumexp_c Q(s, c) - Q(s, c_data)
```

Option TD loss 为：

```text
L_option_td = || Q(s_start, c_m) - target ||^2
```

这个 loss 给 planner 提供 value-maximization perspective，对应 HiSSD 理论中 high-level skill 需要偏向高回报轨迹的思想。区别是：HiSSD 更偏 one-step common skill，而我们是在 segment-level / option-level 上做 duration-aware backup。

保守目标很重要，因为我们是 offline setting。planner 应该偏向离线数据支持过、且 low-level executor 能执行的 skill，而不是利用 Q 函数高估去选择任意 OOD latent skill。

### 8.4 推荐使用方式

这部分应该作为最终方法解释中的 planner value loss，但实现时需要谨慎。它比 supervised boundary 和 semantic losses 更不稳定。

推荐顺序：

1. 先实现 supervised segment skill learning 和 low-level execution。
2. 再加入 segment dynamics prediction。
3. 最后尝试 conservative option-level value learning。

这样可以先让 planner 学到可执行的语义 option，再用 SMDP value target 进一步优化这些 option。

## 9. Task-Specific Low-Level Skill Executor

### 9.1 作用

task-specific low-level executor 的作用是把 common semantic skill 落地成当前任务、当前 agent、当前 local observation 下的 primitive action。

common high-level skill 回答：

```text
应该执行什么协作行为？
```

task-specific executor 回答：

```text
当前 agent 在当前局部状态下应该如何执行这个行为？
```

我们建议使用共享的 low-level decoder，并用 planner 预测出的 skill 对它进行条件化，而不是为每个语义技能单独设计一个完整的 action decoder。

原因包括：

1. 语义 skill label 的数据分布很不均衡，给每个 skill 单独一个 decoder 会让少数类技能严重过拟合。
2. 共享 decoder 能在不同技能、不同任务和不同 entity configuration 之间共享执行知识。
3. 这和 HiSSD 原本的 entity-aware architecture 更兼容。
4. 独立 decoder 会让方法过度依赖一个固定的人工技能集合，不利于泛化。

### 9.2 输入

对于 agent `i`：

```text
input: o_t^i, h_t^i, current predicted skill c_t^i, agent_id_i, last_action_i
```

executor 可以沿用 HiSSD 中 decomposer-based entity encoder 的设计，以适应不同 task 中不同数量的 agents/enemies。

planner 预测出的 skill 可以用几种方式条件化共享 executor：

```text
Option A: 将 skill latent 和 entity/agent features 拼接
Option B: 用 skill latent 生成 FiLM/gating 参数，调制 entity features
Option C: shared trunk + 小型 skill-conditioned adapters
```

第一版建议优先使用 Option A 或 Option B。不建议默认给每个 skill 一个完整独立 decoder。

### 9.3 输出

可以输出 action-value：

```text
Q_i(a | o_t^i, h_t^i, c_t^i)
```

也可以输出用于 behavior cloning 的 action logits：

```text
pi_l^i(a | o_t^i, h_t^i, c_t^i)
```

### 9.4 Loss

低层 executor 可以使用：

```text
L_low_bc = CE(pi_l(a_t | o_t, c_t), a_t^dataset)
```

以及可选的：

```text
L_low_td = offline MARL TD loss with mixer
```

作用：

- `L_low_bc` 保证 planner 预测出的 skill 能够执行。
- `L_low_td` 在稳定的情况下进一步引入 value-aware execution。

潜在问题：

- 如果 observation 本身足够预测动作，executor 可能忽略 `c_t`。

缓解方式：

- 对辅助 reconstruction 加 skill dropout 或 observation dropout。
- 加 skill-use contrastive loss。
- 评估不同 predicted skill 是否真的诱导出不同 action distribution。

## 10. 总体目标函数

完整目标可以写成：

```text
L =
    L_low_bc
  + lambda_b   L_boundary
  + lambda_k   L_skill
  + lambda_sem L_sem
  + lambda_seg L_seg_pred
  + lambda_dur L_duration
  + lambda_td  L_option_td
  + lambda_cql L_cql
```

第一阶段建议使用：

```text
L_stage1 =
    L_low_bc
  + lambda_b   L_boundary
  + lambda_k   L_skill
  + lambda_sem L_sem
  + lambda_dur L_duration
```

第二阶段加入：

```text
L_stage2 = L_stage1 + lambda_seg L_seg_pred
```

第三阶段再尝试：

```text
L_stage3 = L_stage2 + lambda_td L_option_td + lambda_cql L_cql
```

这种 staged design 很重要，因为基于 SMDP 的 planner value learning 在 offline MARL 中最容易不稳定。

## 11. Loss 之间的潜在冲突

### 11.1 Boundary Supervision vs Duration Regularization

`L_boundary` 希望匹配 LF boundary；`L_duration` 希望减少频繁切换。两者天然可能冲突。

建议：

- LF boundary 作为 weak label。
- duration penalty 权重小。
- 不要求所有 segment 都很长。

### 11.2 Semantic Alignment vs Dynamics Prediction

同一个语义技能在不同任务中可能导致不同 dynamics。例如 `FOCUS_FIRE` 在 `3m` 和 `10m` 中的状态变化不同。

建议：

- 不要求 semantic embedding 单独预测 dynamics。
- segment predictor 要条件化 start state 和 task/entity context。

### 11.3 Action Reconstruction vs Skill Discovery

如果 action reconstruction 太强，模型可能学成普通 behavior cloning，并忽略 skill。

建议：

- 检查不同 skill 条件下 action distribution 是否不同。
- 必要时加入 skill-use regularization。
- 不要在训练时给 executor 输入 ground-truth skill embedding。

### 11.4 One-Step Prediction vs Segment-Level Skill

HiSSD 的 one-step forward prediction 会把 skill 拉向 step-level representation，这和 variable-duration skill 有冲突。

建议：

- 替换或降低 one-step prediction 权重。
- 使用 segment-level representation prediction。

### 11.5 Direct `max_c` Option Backup vs Offline OOD

无约束地对 skill 做 max 会造成 OOD overestimation。

建议：

- 使用 learned planner distribution 下的 expectation。
- 加 CQL 风格 conservative regularization。
- 或者只在 observed skills 上做最大化。

## 12. 和已有方法的关系

### 12.1 相比 HiSSD

HiSSD 学习的 common skill 通过 high-level planner 和 forward predictor 编码 temporal transition information 和 value-relevant information。但它的 skill 更偏 step-level 或 fixed-interval。

我们扩展 HiSSD 的地方是：

- 学习 skill boundary。
- 支持 variable-duration skill。
- 引入 LF/LLM segment label 作为语义监督。
- 把 one-step transition prediction 改为 segment-level representation prediction。

### 12.2 相比 LAST

LAST 用 LLM-generated segmentation 引导 demonstration 中的 temporal variational skill discovery，并预测 skill identity 和 switching point。

我们把这个思想迁移到 offline multi-agent cooperation：

- 原始 MARL 轨迹不适合直接交给 LLM 理解。
- 语义监督由 iterative LF pipeline 产生。
- 技能必须支持 decentralized multi-agent execution。
- 测试时策略必须在没有 semantic label 的情况下泛化到未见任务。

### 12.3 相比 Classical Options

Classical options 提供了 variable-duration temporal abstraction 和 semi-MDP value backup 的理论基础。

我们的区别是：

- option 从 offline multi-task demonstrations 中学习。
- option semantics 由 LF/LLM weak labels 监督。
- 执行是 decentralized，训练可以 centralized。

因此，我们的 planner 可以解释为在 SMDP 视角下学习 semantic options。区别在于，option feasibility 不是通过在线探索获得，而是由 offline data support、low-level action reconstruction、segment-level predictability 和 conservative value learning 共同约束。

## 13. 推荐实现路线

### Stage 1: Supervised Semantic Planner

实现：

- 加载 `skill_id`、`skill_flag`、`skill_embedding`。
- planner boundary head。
- planner skill classification head。
- semantic embedding projection head。
- low-level behavior cloning conditioned on predicted skill latent。

避免：

- 把 ground-truth skill embedding 当输入。
- 一开始就做 option-level TD。
- 一开始就预测完整 raw state endpoint。

### Stage 2: Segment-Level Auxiliary Prediction

实现：

- 根据 `skill_flag` 构造 segment。
- 预测 segment start/end representation。
- 可选预测可解释的 segment summary。

### Stage 3: Conservative Option-Level Value Learning

实现：

- 计算 segment return。
- 使用 duration-aware discount `gamma^d`。
- 使用 expectation-based option TD target。
- 加 CQL-style penalty。
- 用 SMDP/options 视角解释 planner value loss。

### Stage 4: Ablation Study

建议 ablation：

1. HiSSD baseline。
2. HiSSD + LF labels，但不做 boundary prediction。
3. 只加 boundary。
4. boundary + skill classification。
5. boundary + skill classification + semantic alignment。
6. 加 segment prediction。
7. 加 option TD。
8. fixed `c_step` vs learned variable duration。
9. 有无 duration regularization。
10. 测试时使用 ground-truth LF labels 作为 oracle upper bound，但不能作为主方法。

## 14. 当前推荐的方法表述

可以把我们的方法概括为：

> 我们从离线多任务 MARL 数据中学习语义化、时间扩展的协作技能。首先，LF/LLM-assisted pipeline 为轨迹提供弱语义分段，包括 skill boundaries、semantic skill identities 和 language embeddings。然后，这些弱标签只在训练时监督一个 causal high-level planner，使其根据 local observation histories 推断何时切换技能以及执行哪个技能。预测出的 skill 在 variable-duration segment 内持续，并条件化一个共享的 task-specific low-level executor。我们的 high-level planner 可以从 SMDP/options 视角解释：每个 segment 定义了一个带持续时间的时间扩展转移，planner value learning 使用 duration-aware return 和 conservative option-level backup，以避免 offline OOD skill。为了让 skill 不只是语义分类器，我们进一步引入 segment-level transition prediction。测试时，策略只依赖 observation，不使用 LF/LLM labels 或 semantic embeddings。

这个形式保留了 HiSSD 的 dynamics/value-aware skill learning 思想，也迁移了 LAST 的 language-guided temporal segmentation 思想，同时避免了训练-测试不一致的问题。
