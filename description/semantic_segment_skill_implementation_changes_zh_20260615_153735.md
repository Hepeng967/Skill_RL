# 语义时间扩展技能方法代码修改记录

本文档记录当前在 HiSSD 源码基础上的最小实现改动，和方法设计文档的对应关系。

相关设计文档：

- `semantic_segment_skill_method.md`
- `semantic_segment_skill_method_zh.md`

## 1. 当前实现范围

本次代码实现的是方法的 **Stage 1: Supervised Semantic Planner**。

已经实现：

1. 让多任务离线训练真正支持通过配置读取增强数据目录。
2. 在 HiSSD 的 high-level planner 表示上增加语义监督 head。
3. 在 planner 训练时加入三类弱监督 loss：
   - boundary prediction loss
   - skill classification loss
   - semantic embedding alignment loss
4. 保持原 HiSSD 主训练流程、value loss、decoder、mixer 和 runner 基本不变。

尚未实现：

1. Segment-level dynamics prediction。
2. SMDP / option-level planner value TD。
3. CQL-style conservative option value penalty。
4. FiLM/gating 形式的 low-level skill-conditioned decoder。

这些内容仍然保留在方法设计中，建议作为 Stage 2 / Stage 3 逐步加入。

## 2. 修改文件总览

### `src/mto.py`

修改内容：

- 创建 `OfflineBuffer` 时增加 `dataset_folder=main_args.offline_data_folder`。

修改原因：

- 原代码虽然在 `sc2_offline.yaml` 中定义了 `offline_data_folder`，但 `mto.py` 没有把它传给 `OfflineBuffer`，导致实际仍然默认读取 `dataset/`。
- 本次修改后，可以通过命令行或配置指定：

```bash
--offline_data_folder="dataset_enhancement"
```

或：

```yaml
offline_data_folder: "dataset_enhancement"
```

从而真正使用增强后的 H5 数据。

对应方法设计：

- 使用 LF/LLM-assisted pipeline 生成的 `skill_id / skill_flag / skill_embedding` 作为训练监督。

## 3. High-Level Planner 语义监督 Head

### `src/modules/agents/multi_task/hissd_agent.py`

修改位置：

- `HISSDAgent.forward_planner_aux`
- `PlannerModel.__init__`
- `PlannerModel.forward_aux`

新增模块：

```python
self.boundary_head
self.skill_cls_head
self.semantic_proj
```

输入：

```text
PlannerModel.forward(...) 生成的 own_out_h
```

输出：

```text
boundary_logits:     预测当前 timestep 是否为 skill boundary
skill_logits:        预测当前 semantic skill id
semantic_embedding:  预测 latent skill 对应的语义 embedding
```

设计解释：

- 这些 head 直接接在 HiSSD 原有 planner 表示上，说明语义监督作用于 high-level planner，而不是额外训练一套独立网络。
- `skill_embedding` 没有作为输入，只作为 alignment target，因此不会造成测试时依赖语义 oracle 的问题。

对应方法设计：

```text
h_t -> planner representation -> boundary / skill id / semantic projection
```

## 4. Controller 接口

### `src/controllers/multi_task/mt_hissd_controller.py`

新增接口：

```python
forward_planner_aux(self, emb_inputs, task)
```

作用：

- 调用 agent 的 `forward_planner_aux`。
- 将 planner auxiliary outputs 从 `[batch*n_agents, dim]` reshape 成：

```text
[batch, n_agents, dim]
```

设计解释：

- 增强数据中的 `skill_id / skill_flag / skill_embedding` 是 trajectory-level 标注，不是每个 agent 独立标注。
- 当前实现中，对所有 agent 的 auxiliary prediction 取平均后再和 trajectory-level label 对齐。

## 5. Learner 中的语义监督 Loss

### `src/learners/multi_task/hissd_learner.py`

新增配置读取：

```python
semantic_skill_supervision
semantic_boundary_coef
semantic_skill_coef
semantic_align_coef
```

新增函数：

```python
_has_semantic_skill_data(batch)
_compute_semantic_planner_loss(batch, aux_outs, mask, t_env, task)
```

### 5.1 自动检测增强字段

只有当 batch 同时包含以下字段时，语义监督才会生效：

```text
skill_flag
skill_id
skill_embedding
```

如果使用原始 HiSSD 数据集，这些字段不存在，semantic loss 自动为 0。

### 5.2 Boundary Prediction Loss

实现：

```python
F.binary_cross_entropy_with_logits(boundary_logits, skill_flag)
```

对应设计：

```text
L_boundary = BCE(b_t, skill_flag_t)
```

作用：

- 监督 planner 学习 variable-duration skill 的切换点。
- 替代固定 `c_step` 作为未来方法核心机制的第一步。

当前限制：

- 代码仍保留 HiSSD 原有 `c_step` 训练循环。
- 本次只是加入 boundary supervision，还没有完全改成 learned boundary rollout。

### 5.3 Skill Classification Loss

实现：

```python
F.cross_entropy(skill_logits, skill_id)
```

对应设计：

```text
L_skill = CE(p_t, skill_id_t)
```

作用：

- 让 planner 预测出的 high-level representation 具有语义可识别性。

当前处理：

- `skill_logits` 先对 agent 维度取平均，再和 trajectory-level `skill_id` 对齐。
- 如果 `skill_id` 超出 `semantic_num_skills` 范围，则该位置不参与 CE loss。

### 5.4 Semantic Alignment Loss

实现：

```python
1 - cosine_similarity(predicted_semantic_embedding, skill_embedding)
```

对应设计：

```text
L_sem = 1 - cosine(W z_t, skill_embedding_t)
```

作用：

- 把 planner latent 表示对齐到语言语义空间。
- 避免 latent skill 只成为不可解释的 task-specific code。

重要约束：

- `skill_embedding` 只作为 target。
- 没有作为 planner 或 low-level decoder 的输入。

## 6. 配置文件

### `src/config/algs/hissd.yaml`

新增配置：

```yaml
semantic_skill_supervision: True
semantic_num_skills: 64
semantic_embedding_dim: 512
semantic_boundary_coef: 1.0
semantic_skill_coef: 1.0
semantic_align_coef: 0.1
```

说明：

- `semantic_skill_supervision=True` 只是允许使用语义监督。
- 如果 batch 中没有增强字段，loss 自动不生效。
- `semantic_num_skills` 需要大于增强数据中最大的 `skill_id`。
- 当前增强数据的 T5 embedding 维度为 512，因此 `semantic_embedding_dim=512`。

## 7. 当前训练目标实际形式

当前 planner 训练 loss 在原 HiSSD 的基础上变为：

```text
L_planner_total =
    L_hissd_planner
  + lambda_b   L_boundary
  + lambda_k   L_skill
  + lambda_sem L_sem
```

其中：

- `L_hissd_planner` 是原 HiSSD 中基于 planner reconstruction 和 TD-error weighting 的 loss。
- `L_boundary`、`L_skill`、`L_sem` 是本次新增的语义辅助监督。

## 8. 和方法设计的对应关系

### 已体现

| 方法设计 | 当前代码体现 |
| --- | --- |
| 语义标签只做监督，不做输入 | `skill_embedding` 只在 loss 中使用 |
| high-level planner 学 boundary | `boundary_head` + `L_boundary` |
| high-level planner 学 semantic skill identity | `skill_cls_head` + `L_skill` |
| latent skill 对齐语言语义 | `semantic_proj` + `L_sem` |
| 使用增强数据集 | `mto.py` 传入 `offline_data_folder` |
| 保持 HiSSD 主干最小改动 | 原 learner/controller/agent 主流程保留 |

### 尚未体现

| 方法设计 | 状态 |
| --- | --- |
| learned boundary 控制执行时 skill switching | 未实现 |
| segment-level dynamics prediction | 未实现 |
| SMDP duration-aware planner value TD | 未实现 |
| conservative option-level CQL penalty | 未实现 |
| shared decoder + FiLM/gating skill modulation | 未实现 |

## 9. 为什么这次不直接实现 SMDP TD

虽然方法设计中 planner value loss 应使用 SMDP/options 视角解释，但本次没有直接加入 SMDP TD，原因是：

1. Offline MARL 中直接做 option-level max backup 容易产生 OOD overestimation。
2. 当前第一步应先验证 planner 是否能从 observation/history 学到 LF 监督下的 boundary 和 semantic skill。
3. Segment-level transition 和 conservative value learning 需要先稳定构造 segment batch。
4. 最小改动原则下，不应一次性重写 HiSSD 的训练主循环。

建议后续顺序：

```text
Stage 1: semantic planner supervision
Stage 2: segment batch + segment-level transition prediction
Stage 3: conservative SMDP planner value loss
```

## 10. 如何运行增强数据版本

运行时需要确保使用增强数据目录，例如：

```bash
python src/main.py --mto --config=hissd --env-config=sc2_offline --task-config=marine-easy-medium-replay --seed=1 --offline_data_folder="dataset_enhancement"
```

如果继续使用原始 `dataset/`，代码仍可运行，但新增 semantic losses 会自动为 0。

## 11. 验证情况

已完成：

```bash
python3 -m py_compile \
  src/mto.py \
  src/controllers/multi_task/mt_hissd_controller.py \
  src/modules/agents/multi_task/hissd_agent.py \
  src/learners/multi_task/hissd_learner.py
```

说明：

- 当前系统 Python 没有安装 `torch`，因此本次只做了语法编译检查。
- 后续建议在正式训练 conda 环境中跑一个小规模 smoke test。
