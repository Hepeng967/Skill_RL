# Semantic Temporally-Extended Skill Learning for Offline Multi-Task MARL

## 1. Background

Offline multi-task multi-agent reinforcement learning aims to learn cooperative policies from fixed datasets collected across multiple source tasks, and then generalize to unseen target tasks without further environment interaction. Recent methods such as ODIS, HiSSD, and SD-CQL study this setting by learning reusable latent skills or representations from offline multi-task data.

However, most existing offline multi-task MARL skill-learning methods operate at a step-wise level. In HiSSD, the high-level planner produces common skills from the current local observations, and these skills are trained to encode useful temporal transition information through state prediction and value-aware objectives. This gives the latent skill a useful representation-learning role, but the skill is still closely tied to each timestep or to a fixed interval such as `c_step`.

This differs from the classical hierarchical reinforcement learning view of skills or options. In the options framework and related multi-agent hierarchical methods, a high-level policy selects an option, and the option persists for a variable number of low-level steps until a termination condition is met. This temporal abstraction is important because meaningful behaviors, such as focus fire, regrouping, advancing, retreating, or hit-and-run, naturally last for multiple timesteps and should not be reselected independently at every step.

In single-agent language-guided skill discovery, methods such as LAST use large language models to provide an initial trajectory segmentation. The model then learns a temporal latent skill structure from the segmented demonstrations. LAST is especially relevant because it separates two roles:

- Language or LLM outputs provide supervision for trajectory-level segmentation.
- The learned model must infer skills and switching points from observations during execution.

This distinction is crucial for our setting. In offline MARL, raw SMAC trajectories are difficult for an LLM to understand directly because observations and actions are low-level numerical vectors with weak semantic readability. Therefore, instead of directly asking an LLM to segment raw trajectories, we construct an iterative labeling-function pipeline to produce weak semantic supervision for trajectory segments.

## 2. Motivation

Our goal is to learn semantic, variable-duration, temporally extended cooperative skills from offline multi-task MARL datasets.

The key motivation is that existing offline multi-task MARL skill methods learn useful latent variables, but those latent variables are not explicitly constrained to be:

1. **Semantic**: aligned with human-understandable cooperative behaviors.
2. **Temporally extended**: persistent across multiple low-level timesteps.
3. **Variable-duration**: allowed to terminate at learned boundaries rather than fixed intervals.
4. **Executable without external labels**: inferred from local observations and history at test time.

Our enhanced dataset provides three weak supervision signals:

- `skill_id_t`: the semantic skill label assigned by labeling functions.
- `skill_flag_t`: whether timestep `t` starts a new skill segment.
- `skill_embedding_t`: a language embedding of the skill name.

These signals should not be used as execution-time inputs. They should only supervise the learning of the high-level planner. This avoids the train-test mismatch where the model depends on semantic labels during training but cannot access them on unseen tasks.

## 3. Problem Formulation

We consider an offline multi-task cooperative MARL setting. Each trajectory contains:

```text
tau = (s_1, o_1^{1:K}, a_1^{1:K}, r_1, ..., s_T, o_T^{1:K}, a_T^{1:K}, r_T)
```

where:

- `s_t` is the global state.
- `o_t^i` is the local observation of agent `i`.
- `a_t^i` is the primitive action of agent `i`.
- `K` is the number of agents.

From the enhanced dataset, each trajectory is also associated with weak segment annotations:

```text
y_t: semantic skill id
f_t: skill boundary flag
e_t: semantic skill embedding
```

The boundary flags induce a sequence of segments:

```text
segment m = [t_m, t_{m+1})
d_m = t_{m+1} - t_m
y_m = y_{t_m}
e_m = e_{t_m}
R_m = sum_{j=0}^{d_m-1} gamma^j r_{t_m+j}
```

The model should learn a high-level planner that predicts when to switch skills and which skill to execute, using only causal local history:

```text
h_t^i = Enc(o_{1:t}^i, a_{1:t-1}^i, id_i)
```

At execution time, no `skill_id`, `skill_flag`, or `skill_embedding` is available.

## 4. Method Overview

We propose a segment-aware hierarchical skill learning framework built on top of HiSSD-style offline multi-task MARL.

The framework has three main components:

1. **Semantic High-Level Planner**
2. **Task-Specific Low-Level Skill Executor**
3. **Segment-Level Auxiliary Predictors**

The overall training pipeline is:

```text
Offline trajectories
    -> LF/LLM-assisted weak semantic segmentation
    -> segment labels: skill_id, skill_flag, skill_embedding
    -> high-level planner learns boundary and skill inference
    -> low-level executor learns action/value under inferred skills
    -> optional segment-level dynamics and option-value learning
```

The central design principle is:

```text
Semantic labels guide skill discovery during training,
but the learned planner autonomously infers skills from observations at test time.
```

## 5. High-Level Planner

### 5.1 Inputs

The high-level planner should be causal and decentralized at execution:

```text
input: h_t^i
```

where `h_t^i` is produced from agent `i`'s observation history, previous action, and agent identity.

During centralized training, auxiliary critics or predictors may use global state `s_t`, but the planner actor itself should not depend on future observations or semantic labels.

### 5.2 Outputs

The planner outputs:

```text
b_t^i = P(switch skill | h_t^i)
p_t^i = P(common semantic skill | h_t^i)
z_t^i = latent executable skill representation
```

To avoid ambiguity, we distinguish the per-step candidate distribution from the actually executed persistent skill:

```text
p_t^i: candidate skill distribution predicted at every timestep
\bar{c}_t^i: persistent skill identity actually used by the executor
z_t^i: task-specific executable latent generated from h_t^i and \bar{c}_t^i
```

Skill persistence is implemented as:

```text
if b_t^i = 1:
    \bar{c}_t^i = sample or argmax p_t^i
else:
    \bar{c}_t^i = \bar{c}_{t-1}^i

z_t^i = g(h_t^i, \bar{c}_t^i, task/entity context)
```

Thus, the planner can evaluate boundary and skill distributions at every timestep, but the semantic option identity is updated only when a boundary is selected. The persistent skill `\bar{c}_t^i` can remain unchanged across a segment, while the per-step executable latent representation `z_t^i` may still vary with the current observation and hidden state. This is important: the semantic intention can remain fixed while its execution adapts to changing local observations.

### 5.3 Relationship to HiSSD

HiSSD's high-level common skill can be interpreted as an observation-derived latent code trained to contain transition-predictive and value-relevant information. Our planner extends this idea in two ways:

1. The skill is selected at learned boundaries rather than every step or fixed `c_step`.
2. The skill is supervised by semantic segment labels, but those labels are not used as policy inputs.

HiSSD's one-step forward prediction objective encourages step-level transition information. We instead prefer a segment-level or representation-level transition objective, because our skill is intended to explain a temporally extended behavior.

## 6. High-Level Planner Losses

The high-level planner should be trained with several complementary objectives.

### 6.1 Boundary Prediction Loss

```text
L_boundary = BCE(b_t, skill_flag_t)
```

Purpose:

- Teaches the planner when to start a new skill.
- Transfers LAST-style trajectory segmentation supervision into MARL.
- Replaces fixed `c_step` skill switching with learned variable-duration switching.

Potential issue:

- Labeling-function boundaries may be noisy.
- If this loss is too strong, the model may overfit LF artifacts.

Mitigation:

- Treat boundary labels as weak supervision.
- Use class balancing because boundary timesteps are sparse.
- Combine with a small duration regularizer.

### 6.2 Semantic Skill Classification Loss

```text
L_skill = CE(p_t, skill_id_t)
```

Purpose:

- Makes planner-predicted skills semantically identifiable.
- Encourages the latent skill space to align with LF-defined cooperative behaviors.

Potential issue:

- The same semantic skill may have different dynamics across tasks.

Mitigation:

- Use `L_skill` to supervise semantic identity, not detailed dynamics.
- Let task-specific execution and dynamics predictors condition on state and task/entity context.

Implementation detail:

The planner predicts `p_t` at every timestep, but the persistent skill `\bar{c}_t` is updated only at boundaries. For training, there are two possible skill classification designs:

```text
Dense supervision:
    CE(p_t, skill_id_t) for all valid timesteps

Boundary-weighted supervision:
    weight_t * CE(p_t, skill_id_t),
    weight_t = 1 + alpha * skill_flag_t
```

We recommend the boundary-weighted version for the first implementation. It gives dense learning signals while emphasizing timesteps where a new skill is actually selected.

### 6.3 Semantic Embedding Alignment Loss

```text
L_sem = 1 - cosine(W z_t, skill_embedding_t)
```

or a contrastive variant:

```text
L_sem_contrastive = InfoNCE(W z_t, skill_embedding_t)
```

Purpose:

- Anchors latent skills to language-derived semantic space.
- Avoids purely task-specific latent codes that are useful but not interpretable.

Important constraint:

- `skill_embedding_t` is used only in the loss.
- It is not fed to the planner or executor as an input during policy execution.

This loss may be applied either to the projection of the persistent skill `\bar{c}_t` or to the projection of `z_t`. If it is applied to `z_t`, it should be interpreted as semantic alignment rather than forcing `z_t` to be constant inside a segment.

### 6.4 Segment Consistency Loss

A naive consistency loss such as `||z_t - z_{t+1}||^2` is not ideal, because `z_t` should adapt to changing observations. Instead, consistency should be defined over semantic identity:

```text
L_consistency = CE(p_t, y_m), for t in segment m
```

or:

```text
L_consistency = variance(pool(W z_t over segment m))
```

Purpose:

- Keeps the semantic identity stable inside a segment.
- Does not force the executable latent vector to be identical at every timestep.

### 6.6 Training-Time Persistence and Loss Computation

Because `\bar{c}_t` depends on discrete boundary decisions, directly training with predicted boundaries from the beginning can destabilize the low-level executor. We therefore recommend a staged training strategy.

Stage 1 uses teacher-forced persistence:

```text
if skill_flag_t = 1:
    \bar{c}_t = ground-truth skill_id_t
else:
    \bar{c}_t = \bar{c}_{t-1}
z_t = g(h_t, \bar{c}_t)
```

This lets the low-level executor first learn how to execute a correct persistent semantic skill.

Stage 2 uses mixed or scheduled persistence:

```text
with probability rho:
    use predicted b_t and p_t to update \bar{c}_t
otherwise:
    use ground-truth skill_flag_t and skill_id_t
```

Stage 3 uses predicted persistence:

```text
if predicted b_t = 1:
    \bar{c}_t = sample or argmax p_t
else:
    \bar{c}_t = \bar{c}_{t-1}
```

Different losses use different variables:

```text
L_boundary: b_t vs skill_flag_t
L_skill: p_t vs skill_id_t
L_sem: projection(\bar{c}_t or z_t) vs skill_embedding_t
L_low_bc: action decoder conditioned on z_t = g(h_t, \bar{c}_t)
L_seg_pred: segment-start \bar{c}_{t_m} or pooled z_t predicts segment outcome
L_option_td: segment-start \bar{c}_{t_m} defines the SMDP option
```

This design preserves temporal persistence while still allowing dense per-timestep training signals.

### 6.5 Duration or MDL-Style Regularization

```text
L_duration = penalty(short segments or excessive switches)
```

Purpose:

- Prevents degenerate step-wise switching.
- Encourages reusable temporally extended skills.

Relationship to LAST:

- LAST uses an MDL-inspired objective to balance compression and reusability.
- Our version can use a simpler boundary frequency penalty initially.

Potential conflict:

- This loss conflicts with `L_boundary` if LF labels contain short valid segments.

Mitigation:

- Keep this weight small.
- Apply it only to predicted boundaries, not to supervised LF boundaries.
- Or penalize only pathological one-step switching.

## 7. Segment-Level Dynamics Objective

### 7.1 Why Not Directly Predict Raw `s_end`

A direct objective:

```text
q(s_end | s_start, c_segment, duration)
```

is theoretically attractive but can be difficult in SMAC:

- Raw global state is high-dimensional and contains many irrelevant details.
- Different tasks have different numbers of agents and enemies.
- The same semantic skill can cause different state changes in different tasks.

Therefore, a more realistic objective is representation-level segment prediction:

```text
e_start = StateEnc(s_start)
e_end = StateEnc(s_end)
q_phi(e_end | e_start, c_segment, duration, task/entity context)
```

with:

```text
L_seg_pred = || q_phi(e_start, c_segment, duration) - stopgrad(e_end) ||^2
```

### 7.2 Purpose

This objective is the segment-level counterpart of HiSSD's forward predictor.

It encourages the high-level skill to contain information about:

- The expected temporal evolution of the environment.
- The cooperative effect of the skill over multiple low-level steps.
- The connection between semantic skill identity and actual state transition.

### 7.3 Why It Is Feasible

This is feasible because segment boundaries are already available in the enhanced dataset. For each segment, we can construct:

```text
s_start = s_{t_m}
s_end = s_{t_{m+1}}
d = t_{m+1} - t_m
c = planner latent or skill distribution at t_m
```

The predictor can be implemented as an auxiliary module. It does not need environment interaction and does not affect execution directly.

### 7.4 Recommended Initial Version

For the first implementation, avoid predicting the full raw state. Prefer one of:

1. Predict an encoded global state representation.
2. Predict state deltas in important dimensions, such as health changes, dead ally/enemy count, or distance statistics.
3. Predict segment summary statistics, such as total reward, enemies killed, allies lost, or average distance change.

This keeps the objective stable and interpretable.

## 8. SMDP-Based Planner Value Objective

### 8.1 Theoretical Basis

For a temporally extended option with duration `d`, the semi-MDP Bellman target is:

```text
Q(s_t, c_t) = R_{t:t+d} + gamma^d max_c Q(s_{t+d}, c)
```

where:

```text
R_{t:t+d} = sum_{j=0}^{d-1} gamma^j r_{t+j}
```

This is standard in option and semi-MDP reinforcement learning.

Therefore, the high-level planner's value learning should be explained from the SMDP/options perspective. Once a predicted semantic skill persists for multiple primitive steps, the planner is no longer making a one-step decision. It selects a temporally extended option, receives the discounted reward accumulated during the option, and then backs up from the state reached at the option boundary.

In our setting, a segment from the enhanced dataset provides a natural SMDP transition:

```text
(s_start, c_segment, d, R_segment, s_end)
```

where:

```text
s_start = s_{t_m}
s_end = s_{t_{m+1}}
d = t_{m+1} - t_m
R_segment = sum_{j=0}^{d-1} gamma^j r_{t_m+j}
```

### 8.2 Offline MARL Risk

In offline MARL, directly using:

```text
max_c Q(s_{t+d}, c)
```

can select out-of-distribution skills that were not observed in the dataset. This is risky and can lead to overestimated Q-values.

### 8.3 Conservative Practical Target for Planner Value

We should use a behavior-constrained or expectation-based target:

```text
target = R_m + gamma^{d_m} E_{c' ~ pi_h(. | h_end)} Q_target(s_end, c')
```

Optionally add a CQL-style conservative penalty:

```text
L_cql = logsumexp_c Q(s, c) - Q(s, c_data)
```

The option TD loss becomes:

```text
L_option_td = || Q(s_start, c_m) - target ||^2
```

This loss gives the planner a value-maximization perspective analogous to HiSSD's reward-weighted high-level objective, but at the segment level rather than the one-step level.

The conservative target is important because our planner is trained from offline data. It should prefer skills supported by the dataset and executable by the low-level policy, instead of exploiting arbitrary latent skills that only look good under an overestimated Q function.

### 8.4 Recommended Usage

The planner value loss should be part of the final method explanation, but it should be introduced carefully in implementation. It is more fragile than supervised boundary and semantic losses.

Recommended order:

1. First implement supervised segment skill learning and low-level execution.
2. Then add segment dynamics prediction.
3. Finally add conservative option-level value learning.

This lets the planner first learn feasible semantic options before using SMDP value targets to optimize them.

## 9. Task-Specific Low-Level Skill Executor

### 9.1 Purpose

The task-specific low-level executor grounds a common semantic skill into primitive actions for a particular task, agent, and local observation.

The common high-level skill answers:

```text
What cooperative behavior should be executed?
```

The task-specific executor answers:

```text
How should this agent execute that behavior in the current local state?
```

We recommend using a shared low-level decoder conditioned on the predicted skill, instead of building a separate action decoder for every semantic skill.

The reason is practical and conceptual:

1. Semantic skill labels are imbalanced, so a separate decoder for each skill would overfit rare skills.
2. A shared decoder allows transfer across skills, tasks, and entity configurations.
3. It is more compatible with HiSSD's entity-aware architecture.
4. It avoids making the method depend on a fixed closed set of manually assigned skill-specific modules.

### 9.2 Inputs

For agent `i`:

```text
input: o_t^i, h_t^i, current predicted skill c_t^i, agent_id_i, last_action_i
```

The executor may also use task/entity-aware encoders similar to HiSSD's decomposer-based architecture.

The predicted skill can condition the shared executor in several ways:

```text
Option A: concatenate skill latent with entity/agent features
Option B: use FiLM/gating from skill latent to modulate entity features
Option C: use a shared trunk with small skill-conditioned adapters
```

The first implementation should prefer Option A or B. A full independent decoder per skill is not recommended as the default design.

### 9.3 Outputs

```text
Q_i(a | o_t^i, h_t^i, c_t^i)
```

or action logits for behavior cloning:

```text
pi_l^i(a | o_t^i, h_t^i, c_t^i)
```

### 9.4 Losses

The low-level executor can be trained with:

```text
L_low_bc = CE(pi_l(a_t | o_t, c_t), a_t^dataset)
```

and optionally:

```text
L_low_td = offline MARL TD loss with mixer
```

Purpose:

- `L_low_bc` ensures the predicted skill is executable.
- `L_low_td` improves value-aware execution if stable.

Potential issue:

- The executor may ignore `c_t` if local observation alone predicts the action.

Mitigation:

- Add skill dropout or observation dropout during auxiliary reconstruction.
- Add a skill-use contrastive loss.
- Evaluate whether different predicted skills induce different action distributions.

## 10. Overall Objective

A practical full objective is:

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

For the first stable implementation, use:

```text
L_stage1 =
    L_low_bc
  + lambda_b   L_boundary
  + lambda_k   L_skill
  + lambda_sem L_sem
  + lambda_dur L_duration
```

Then add:

```text
L_stage2 = L_stage1 + lambda_seg L_seg_pred
```

Finally try:

```text
L_stage3 = L_stage2 + lambda_td L_option_td + lambda_cql L_cql
```

This staged design is important because SMDP-style planner value learning is the most unstable part in offline MARL.

## 11. Potential Conflicts Among Losses

### 11.1 Boundary Supervision vs Duration Regularization

`L_boundary` encourages matching LF boundaries. `L_duration` discourages frequent switching. These can conflict.

Recommendation:

- Treat LF boundaries as weak labels.
- Use a small duration penalty.
- Do not force all predicted segments to be long.

### 11.2 Semantic Alignment vs Dynamics Prediction

The same semantic skill may imply different state changes across tasks. For example, `FOCUS_FIRE` in `3m` and `10m` can have different transition effects.

Recommendation:

- Do not require semantic embedding alone to predict dynamics.
- Condition segment predictor on start state and task/entity context.

### 11.3 Action Reconstruction vs Skill Discovery

If action reconstruction is too strong, the model may learn a behavior-cloning policy that ignores the skill.

Recommendation:

- Monitor action distribution conditioned on different skills.
- Add skill-use regularization if needed.
- Avoid feeding ground-truth skill embeddings to the executor at training time.

### 11.4 One-Step Prediction vs Segment-Level Skill

HiSSD's one-step forward prediction can push the skill toward step-level representation. This conflicts with variable-duration skills.

Recommendation:

- Replace or downweight one-step prediction.
- Prefer segment-level representation prediction.

### 11.5 Direct `max_c` Option Backup vs Offline OOD

Unconstrained max over skills can overestimate unseen skills.

Recommendation:

- Use expectation under the learned planner distribution.
- Add CQL-style conservative regularization.
- Or restrict maximization to observed skills.

## 12. Relationship to Existing Methods

### 12.1 Compared with HiSSD

HiSSD learns common skills that encode temporal transition information and value-relevant information through a high-level planner and forward predictor. However, its skill representation is still step-level or fixed-interval.

Our method extends HiSSD by:

- Learning skill boundaries.
- Supporting variable-duration skills.
- Using semantic supervision from LF/LLM-generated segment labels.
- Moving transition prediction from one-step to segment-level representation prediction.

### 12.2 Compared with LAST

LAST uses LLM-generated segmentations to guide temporal variational skill discovery from demonstrations. It predicts both skill identity and switching points.

Our method adapts this idea to offline multi-agent cooperation, where:

- Raw trajectories are not directly readable by LLMs.
- Semantic supervision is generated through an iterative LF pipeline.
- Skills must support decentralized multi-agent execution.
- The learned policy must generalize to unseen tasks without semantic labels at test time.

### 12.3 Compared with Classical Options

Classical options provide the theoretical foundation for variable-duration temporal abstraction and semi-MDP value backups.

Our method differs because:

- Options are learned from offline multi-task demonstrations.
- Option semantics are weakly supervised by LF/LLM labels.
- Execution is decentralized but training can use centralized information.

In this sense, our planner can be interpreted as learning semantic options under an SMDP view. The difference is that option feasibility is not obtained through online exploration. Instead, it is constrained by offline data support, low-level action reconstruction, segment-level predictability, and conservative value learning.

## 13. Recommended Implementation Roadmap

### Stage 1: Supervised Semantic Planner

Implement:

- Dataset loading for `skill_id`, `skill_flag`, `skill_embedding`.
- Planner boundary head.
- Planner skill classification head.
- Semantic embedding projection head.
- Low-level behavior cloning conditioned on predicted skill latent.

Avoid:

- Ground-truth skill embedding as input.
- Option-level TD.
- Full raw state endpoint prediction.

### Stage 2: Segment-Level Auxiliary Prediction

Implement:

- Segment construction from `skill_flag`.
- Segment start/end representation prediction.
- Optional prediction of interpretable segment summaries.

### Stage 3: Conservative Option-Level Value Learning

Implement:

- Segment return computation.
- Duration-aware discount `gamma^d`.
- Expectation-based option TD target.
- CQL-style penalty over skills.
- Planner value loss from the SMDP/options perspective.

### Stage 4: Ablation Study

Suggested ablations:

1. HiSSD baseline.
2. HiSSD with LF labels but no boundary prediction.
3. Boundary only.
4. Boundary + skill classification.
5. Boundary + skill classification + semantic alignment.
6. Add segment prediction.
7. Add option TD.
8. Fixed `c_step` vs learned variable duration.
9. With vs without duration regularization.
10. Ground-truth LF labels at test time as an oracle upper bound, not as the main method.

## 14. Current Best Method Statement

The method can be summarized as:

> We learn semantic temporally-extended cooperative skills from offline multi-task MARL data. An LF/LLM-assisted pipeline provides weak trajectory segment labels, including skill boundaries, semantic skill identities, and language embeddings. These labels supervise a causal high-level planner to infer when to switch skills and which skill to execute from local observation histories. The predicted skill persists across a variable-duration segment and conditions a shared task-specific low-level executor. The high-level planner is interpreted under an SMDP/options view: each segment defines a temporally extended transition with duration-aware return, and planner value learning uses conservative option-level backups to avoid offline OOD skills. To make the skill useful beyond semantic classification, we also train auxiliary segment-level transition predictors. At test time, the learned policy requires only observations and does not use LF/LLM labels or semantic embeddings.

This formulation keeps the strongest parts of HiSSD and LAST while avoiding the main train-test mismatch risk.
