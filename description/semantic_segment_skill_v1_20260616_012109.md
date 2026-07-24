# 语义分段时间扩展技能方法 v1

本文档重新定义当前方法的核心逻辑。重点是：我们要做的不是简单给 HiSSD 增加语义辅助 loss，也不是照搬 LAST 的单智能体 posterior-prior 框架，而是在离线多智能体任务中，让 HiSSD 的 **team-level common skill** 具备明确的持续时间。

核心原则：

```text
skill 在高层时刻被采样一次；
随后在一段 primitive timesteps 内保持不变；
直到下一个语义边界或高层切换点才重新采样。
```

也就是说，我们采用的是 **variable-duration hard skill persistence**，而不是每个 step 都重新采样 skill，也不是 soft memory 混合。

## 1. 方法动机

原始 HiSSD 使用固定 `c_step` 控制 high-level common skill 的持续时间：

```text
if t % c_step == 0:
  sample common skill
else:
  keep previous common skill
```

这个机制有两个问题：

1. 固定 `c_step` 不一定符合真实多智能体协作阶段。
2. 之前实验中 `c_step=5` 的 HiSSD 效果明显下降，说明粗暴固定间隔会破坏低层控制或 high-level credit assignment。

我们的语义分段数据提供了更合理的时间结构：

```text
skill_flag_t      当前 timestep 是否是一个新技能段的起点
skill_id_t        当前 timestep 所属的语义技能类别
skill_embedding_t 当前 timestep 所属语义技能的语言 embedding
```

因此，我们希望用语义边界替代固定 `c_step`，让 common skill 的持续时间由轨迹中的语义阶段决定。

## 2. 和已有技能方法的关系

无论是 option 框架、单智能体技能学习，还是多智能体技能发现，技能具有持续时间通常都意味着：

```text
sample skill z
execute low-level policy with fixed z for several primitive steps
terminate or switch
sample next skill
```

对应到几个相关方法：

- Option / HRL：option 被选择后持续执行，直到 termination。
- 固定间隔技能方法：每 `H` 步采样一次 skill，接下来 `H` 步 skill 不变。
- VOMASD / ODIS / HiSSD：high-level skill 通常按 `c_step` 采样，低层连续使用该 skill。
- LAST：每步判断是否 switch；如果不 switch，就沿用上一次采样的 skill。本质仍是 variable-duration hard persistence。

因此，我们的方法也应该遵循这个定义：

```text
boundary 决定何时重新采样；
segment 内 current skill 保持不变；
low-level controller 每步执行动作；
loss 覆盖 segment 内所有 timestep。
```

## 3. HiSSD 中的两类 skill

HiSSD 的图和代码中有两类 skill，不能混淆。

### 3.1 Common Skill

```text
c_s: team-level common skill
```

它来自 high-level planner / coordination policy，表示跨智能体共享的协作阶段。例如：

- 接近敌人
- 集火攻击
- 拉扯撤退
- 分散包围

我们的语义分段主要作用于 common skill。

### 3.2 Task-Specific Skill

```text
z_t: task-specific skill
```

它来自 HiSSD 原有 task-specific encoder / discriminator 分支，负责当前任务和当前局部状态下的动作执行细节。

因此 low-level controller 的形式应为：

```text
pi_l(a_t | o_t, c_s, z_t)
```

其中：

- `c_s` 是当前语义 segment 的 common skill，在 segment 内保持不变。
- `z_t` 可以每个 timestep 根据当前 observation/history 更新。
- `o_t` 是当前观测。

## 4. 我们的方法定义

给定一条离线轨迹：

```text
tau = {(o_t, a_t, r_t)}_{t=1}^T
```

语义分段给出若干 segment：

```text
S_1 = [b_1, e_1]
S_2 = [b_2, e_2]
...
S_M = [b_M, e_M]
```

其中 `b_m` 是第 `m` 个 segment 的起点，满足：

```text
skill_flag_{b_m} = 1
```

对每个 segment，我们只在起点采样一次 common skill：

```text
c_m = Planner(o_{b_m}, h_{b_m})
```

然后在整个 segment 内保持不变：

```text
for t in [b_m, e_m]:
  a_t ~ pi_l(o_t, c_m, z_t)
```

这就是本文方法的核心：

```text
segment-level common skill
step-level task-specific skill
step-level low-level action decoding
dense timestep loss
```

## 5. 训练时如何避免“每条轨迹只有 5、6 个训练信号”

虽然 common skill 只在 segment 起点采样，但动作 loss 并不是只在 segment 起点计算。

对一个 segment：

```text
S_m = [b_m, e_m]
c_m = Planner(o_{b_m}, h_{b_m})
```

我们对 segment 内所有 timestep 都计算 low-level action loss：

```text
L_action(S_m) =
  sum_{t=b_m}^{e_m}
    CE(pi_l(a_t | o_t, c_m, z_t), a_t)
```

因此：

- skill 采样是 sparse 的；
- skill 使用是持续的；
- action 监督是 dense 的；
- 每个 timestep 的 action loss 都会回传到该 segment 的 common skill `c_m`。

这和 VOMASD / HiSSD 的窗口训练逻辑一致：skill 可以低频采样，但低层动作重构覆盖整个技能持续区间。

## 6. 训练阶段的边界使用方式

第一阶段训练中，我们可以使用语义标注边界作为 high-level skill 的采样点：

```text
if skill_flag_t == 1:
  current_common_skill = Planner(o_t, h_t)
else:
  current_common_skill = current_common_skill
```

这不是让 `skill_flag` 成为测试时 oracle，而是用它定义离线训练中的技能段。

训练目标是让 planner 在语义段起点产生一个 common skill，该 common skill 能解释接下来整个 segment 内的动作行为。

## 7. 测试时如何切换 skill

测试时没有 `skill_flag`，因此需要 learned boundary predictor 或 fallback duration policy。

推荐采用：

```text
boundary_t = BoundaryHead(o_t, h_t, previous_common_skill)
```

测试 rollout：

```text
if t == 0:
  current_common_skill = Planner(o_t, h_t)
elif boundary_t == 1:
  current_common_skill = Planner(o_t, h_t)
else:
  keep current_common_skill
```

也就是：

```text
每步判断是否切换；
只有切换时才重新采样；
不切换时 skill 完全保持不变。
```

为了降低训练测试不一致，训练后期可以加入 predicted-boundary rollout：

```text
Stage 1:
  使用 ground-truth skill_flag 切换，稳定训练 low-level decoder。

Stage 2:
  混合 ground-truth boundary 和 predicted boundary。

Stage 3:
  使用 predicted boundary 训练/验证 rollout。
```

但无论使用哪种 boundary，segment 内的 skill 都是 hard held fixed。

## 8. Planner 和 Boundary 的关系

planner 每个 timestep 都可以计算候选 skill 和 boundary logit：

```text
h_t = PlannerEncoder(o_t, history_t)
candidate_c_t = SkillHead(h_t)
boundary_logit_t = BoundaryHead(h_t, previous_common_skill)
```

但真正输入 decoder 的 `current_common_skill` 只有在 boundary 发生时才更新：

```text
if switch_t:
  current_common_skill = candidate_c_t
else:
  current_common_skill = current_common_skill
```

因此：

- `candidate_c_t` 可以每步预测；
- `current_common_skill` 不是每步变化；
- decoder 使用的是 `current_common_skill`，不是每步新的 `candidate_c_t`。

这点是区分“step-wise skill”和“duration skill”的关键。

## 9. Loss 设计

总目标：

```text
L_total =
    L_action_dense
  + lambda_value    L_value
  + lambda_boundary L_boundary
  + lambda_skill    L_skill
  + lambda_sem      L_semantic
  + lambda_cons     L_segment_consistency
```

### 9.1 Dense Action Loss

对每个 segment 内所有 timestep 计算：

```text
L_action_dense =
  sum_m sum_{t in S_m}
    CE(pi_l(a_t | o_t, c_m, z_t), a_t)
```

这里 `c_m` 在 `S_m` 内保持不变。

### 9.2 Boundary Loss

每个 timestep 预测是否为新 segment 起点：

```text
L_boundary =
  BCE(boundary_logit_t, skill_flag_t)
```

由于 boundary 正样本较少，需要考虑：

- positive weight
- focal loss
- boundary recall / precision / F1 监控

### 9.3 Skill Classification Loss

在 segment 起点或 segment 内监督 common skill 的语义类别。

推荐方式：

```text
L_skill =
  1 / M * sum_m CE(SkillCls(c_m), skill_id_m)
```

其中 `M` 是 segment 数量。

也可以将 `skill_id_m` 展开到 segment 内每个 timestep，但必须按 segment 归一化，避免长 segment 占过大权重：

```text
L_skill =
  1 / M * sum_m [
    1 / |S_m| * sum_{t in S_m}
      CE(SkillCls(c_m), skill_id_t)
  ]
```

由于 `c_m` 本身在 segment 内不变，两种形式在语义上接近。

### 9.4 Semantic Alignment Loss

将实际用于 decoder 的 common skill 对齐到语言 embedding：

```text
L_semantic =
  1 / M * sum_m
    (1 - cosine(SemanticProj(c_m), skill_embedding_m))
```

重要约束：

```text
skill_embedding 只作为 target；
不能作为测试时 planner 或 controller 的输入。
```

### 9.5 Segment Consistency Loss

由于 `c_m` 已经 hard held fixed，显式的 intra-segment consistency 不是必须项。

如果实现中 planner 仍每步输出候选 `candidate_c_t`，可以加一个辅助约束：

```text
L_segment_consistency =
  sum_m sum_{t in S_m}
    || candidate_c_t - stopgrad(c_m) ||^2
```

这个 loss 的作用是让 segment 内每个 timestep 的 planner 表示都靠近该 segment 起点的 common skill，帮助 boundary 预测不完美时仍能产生稳定 skill。

但 decoder 的主输入仍然是 hard persisted `c_m`。

## 10. Value / Planner Loss

第一阶段不建议直接重写成复杂 SMDP value backup。

更稳妥的处理：

```text
保留 HiSSD 原有 value / planner / IQL 训练框架；
只改变 common skill 的采样和持续方式；
让 action/value loss 在 segment 内都使用同一个 current_common_skill。
```

后续如果当前版本稳定，可以再考虑：

```text
segment return R_m = sum_{t in S_m} gamma^{t-b_m} r_t
duration-aware SMDP backup
conservative option-level value regularization
```

但这应作为 Stage 2，而不是第一版核心。

## 11. 与 VAE / Posterior-Prior 的关系

当前方法不强制做完整 LAST-style posterior-prior VAE。

原因：

1. LAST 是单智能体长任务环境，我们是离线多智能体 SMAC transfer。
2. 多智能体 joint trajectory posterior 复杂，容易引入额外不稳定性。
3. 语义分段标签本身是 weak supervision，不一定适合作为精确 posterior distribution。

因此第一版更适合定义为：

```text
semantic segment supervised temporal common skill learning
```

如果未来要扩展成 VAE-style，可以引入：

```text
posterior q(c_m | o_{b_m:e_m}, a_{b_m:e_m}, semantic_m)
prior     p(c_m | o_{b_m}, h_{b_m})
KL(q || p)
```

但测试时仍只能使用 prior。

## 12. 推荐代码实现路径

### 12.1 Agent / Planner

在 `hissd_agent.py` 中，需要让 planner 输出：

```text
candidate_common_skill
boundary_logits
skill_logits
semantic_embedding_pred
```

并确保：

```text
skill_logits / semantic_embedding_pred
```

监督的是实际输入 decoder 的 common skill 表示，而不是旁路 hidden。

### 12.2 Controller

在 `mt_hissd_controller.py` 中维护：

```python
self.current_common_skill
```

训练时：

```python
if t == 0 or skill_flag_t == 1:
    self.current_common_skill = candidate_common_skill_t
else:
    keep self.current_common_skill
```

测试时：

```python
if t == 0 or predicted_boundary_t == 1:
    self.current_common_skill = candidate_common_skill_t
else:
    keep self.current_common_skill
```

### 12.3 Learner

将 `train_vae` 中固定 `c_step` 的非重叠窗口逻辑改为 segment-aware loop：

```python
for each episode:
    current_common_skill = None

    for t in range(T):
        candidate_common_skill, aux = planner(obs_t, history_t)

        if t == 0 or skill_flag_t == 1:
            current_common_skill = candidate_common_skill

        z_t = task_specific_encoder(obs_t, history_t)
        action_logits_t = decoder(obs_t, current_common_skill, z_t)

        accumulate action loss
        accumulate boundary / skill / semantic loss
```

注意：

```text
skill 只在 segment 起点更新；
action loss 每个 timestep 都算；
segment 内所有 action loss 都回传到同一个 common skill。
```

### 12.4 测试 / 评估

必须增加 predicted-boundary rollout 评估：

```text
test mode:
  不使用 skill_flag
  只使用 boundary head 判断是否切换
```

需要记录：

```text
boundary precision / recall / F1
gt avg segment length
pred avg segment length
skill classification accuracy
semantic cosine similarity
teacher-boundary action loss
predicted-boundary action loss
```

## 13. 与当前旧实现的区别

旧实现：

```text
HiSSD 原流程
+ boundary auxiliary loss
+ skill classification auxiliary loss
+ semantic alignment auxiliary loss
```

问题：

```text
skill_flag 没有真正控制 common skill 的持续；
decoder 没有显式使用 segment-level hard persisted skill；
语义分段只是 auxiliary supervision；
方法仍然接近 c_step HiSSD。
```

新方法：

```text
skill_flag 定义训练时 high-level skill 采样点；
common skill 在 segment 内 hard held fixed；
decoder 每步使用同一个 current_common_skill；
action/value loss dense 覆盖整个 segment；
测试时 boundary predictor 决定何时重新采样。
```

## 14. 方法一句话概括

我们的方法是：

```text
Semantic segment guided variable-duration common skill learning for offline multi-agent transfer.
```

更具体地说：

```text
LLM/LF 语义分段用于定义 team-level common skill 的持续区间；
common skill 只在语义边界采样，并在 segment 内保持不变；
task-specific skill 仍每步适应当前任务和局部状态；
low-level controller 每步执行动作并提供 dense 训练信号；
测试时由 learned boundary predictor 决定何时切换 common skill。
```

这才真正体现“技能具备持续时间”。
