# ODIS 数据集结构文档
本文档详细描述了ODIS原始数据集的结构、格式和统计信息。
---
## 数据集概览
数据集目录结构：
```
dataset/
├── <task_name>/          # 任务名称（如 3m, 5m_vs_6m）
│   ├── expert/           # Expert质量数据
│   │   └── <run_name>/   # 运行目录（包含时间戳）
│   │       ├── part_0.h5
│   │       ├── part_1.h5
│   │       └── ...
│   ├── medium/           # Medium质量数据
│   └── medium-replay/    # Medium-replay质量数据
└── ...
```

**总任务数**: 9

### 数据质量说明
- **expert**: 2s
- **medium**: 中等性能策略收集的数据
- **medium-replay**: 从medium数据中重放采样得到的数据

---
## 任务: 10m
**总episode数**: 4,331
**总数据大小**: 91.05 MB

### EXPERT 数据
#### Run: qmix_2022-04-01_20-05-00
- **Part文件数**: 1
- **总episode数**: 2,000
- **总数据大小**: 44.43 MB
- **智能体数量**: 10
- **最大时间步数**: 121
- **平均episode长度**: 27.2 步

**数据字段**:
| 字段名 | 形状 | 数据类型 | 说明 |
|--------|------|----------|------|
| `actions` | 2000 × 121 × 10 × 1 | int64 | 动作ID [episodes, max_t, n_agents] |
| `actions_onehot` | 2000 × 121 × 10 × 16 | float32 | 动作one-hot编码 [episodes, max_t, n_agents, n_actions] |
| `avail_actions` | 2000 × 121 × 10 × 16 | int32 | 可用动作掩码 [episodes, max_t, n_agents, n_actions] |
| `filled` | 2000 × 121 × 1 | int64 | 填充标记（1=有效，0=无效）[episodes, max_t, 1] |
| `obs` | 2000 × 121 × 10 × 100 | float32 | 观测数据 [episodes, max_t, n_agents, obs_dim] |
| `reward` | 2000 × 121 × 1 | float32 | 奖励 [episodes, max_t, 1] |
| `state` | 2000 × 121 × 230 | float32 | 全局状态 [episodes, max_t, state_dim] |
| `terminated` | 2000 × 121 × 1 | uint8 | 终止标记 [episodes, max_t, 1] |

### MEDIUM 数据
#### Run: qmix_2022-04-03_21-23-19
- **Part文件数**: 1
- **总episode数**: 2,000
- **总数据大小**: 38.23 MB
- **智能体数量**: 10
- **最大时间步数**: 121
- **平均episode长度**: 37.2 步

**数据字段**:
| 字段名 | 形状 | 数据类型 | 说明 |
|--------|------|----------|------|
| `actions` | 2000 × 121 × 10 × 1 | int64 | 动作ID [episodes, max_t, n_agents] |
| `actions_onehot` | 2000 × 121 × 10 × 16 | float32 | 动作one-hot编码 [episodes, max_t, n_agents, n_actions] |
| `avail_actions` | 2000 × 121 × 10 × 16 | int32 | 可用动作掩码 [episodes, max_t, n_agents, n_actions] |
| `filled` | 2000 × 121 × 1 | int64 | 填充标记（1=有效，0=无效）[episodes, max_t, 1] |
| `obs` | 2000 × 121 × 10 × 100 | float32 | 观测数据 [episodes, max_t, n_agents, obs_dim] |
| `reward` | 2000 × 121 × 1 | float32 | 奖励 [episodes, max_t, 1] |
| `state` | 2000 × 121 × 230 | float32 | 全局状态 [episodes, max_t, state_dim] |
| `terminated` | 2000 × 121 × 1 | uint8 | 终止标记 [episodes, max_t, 1] |

### MEDIUM-REPLAY 数据
#### Run: qmix_2022-04-03_21-23-19
- **Part文件数**: 1
- **总episode数**: 331
- **总数据大小**: 8.40 MB
- **智能体数量**: 10
- **最大时间步数**: 121
- **平均episode长度**: 31.3 步

**数据字段**:
| 字段名 | 形状 | 数据类型 | 说明 |
|--------|------|----------|------|
| `actions` | 331 × 121 × 10 × 1 | int64 | 动作ID [episodes, max_t, n_agents] |
| `actions_onehot` | 331 × 121 × 10 × 16 | float32 | 动作one-hot编码 [episodes, max_t, n_agents, n_actions] |
| `avail_actions` | 331 × 121 × 10 × 16 | int32 | 可用动作掩码 [episodes, max_t, n_agents, n_actions] |
| `filled` | 331 × 121 × 1 | int64 | 填充标记（1=有效，0=无效）[episodes, max_t, 1] |
| `obs` | 331 × 121 × 10 × 100 | float32 | 观测数据 [episodes, max_t, n_agents, obs_dim] |
| `reward` | 331 × 121 × 1 | float32 | 奖励 [episodes, max_t, 1] |
| `state` | 331 × 121 × 230 | float32 | 全局状态 [episodes, max_t, state_dim] |
| `terminated` | 331 × 121 × 1 | uint8 | 终止标记 [episodes, max_t, 1] |

---
## 任务: 2s3z
**总episode数**: 8,506
**总数据大小**: 99.36 MB

### EXPERT 数据
#### Run: qmix_2022-04-02_14-48-43
- **Part文件数**: 1
- **总episode数**: 2,000
- **总数据大小**: 24.35 MB
- **智能体数量**: 5
- **最大时间步数**: 121
- **平均episode长度**: 47.0 步

**数据字段**:
| 字段名 | 形状 | 数据类型 | 说明 |
|--------|------|----------|------|
| `actions` | 2000 × 121 × 5 × 1 | int64 | 动作ID [episodes, max_t, n_agents] |
| `actions_onehot` | 2000 × 121 × 5 × 11 | float32 | 动作one-hot编码 [episodes, max_t, n_agents, n_actions] |
| `avail_actions` | 2000 × 121 × 5 × 11 | int32 | 可用动作掩码 [episodes, max_t, n_agents, n_actions] |
| `filled` | 2000 × 121 × 1 | int64 | 填充标记（1=有效，0=无效）[episodes, max_t, 1] |
| `obs` | 2000 × 121 × 5 × 80 | float32 | 观测数据 [episodes, max_t, n_agents, obs_dim] |
| `reward` | 2000 × 121 × 1 | float32 | 奖励 [episodes, max_t, 1] |
| `state` | 2000 × 121 × 120 | float32 | 全局状态 [episodes, max_t, state_dim] |
| `terminated` | 2000 × 121 × 1 | uint8 | 终止标记 [episodes, max_t, 1] |

### MEDIUM 数据
#### Run: qmix_2022-04-25_01-33-31
- **Part文件数**: 1
- **总episode数**: 2,000
- **总数据大小**: 21.32 MB
- **智能体数量**: 5
- **最大时间步数**: 121
- **平均episode长度**: 46.2 步

**数据字段**:
| 字段名 | 形状 | 数据类型 | 说明 |
|--------|------|----------|------|
| `actions` | 2000 × 121 × 5 × 1 | int64 | 动作ID [episodes, max_t, n_agents] |
| `actions_onehot` | 2000 × 121 × 5 × 11 | float32 | 动作one-hot编码 [episodes, max_t, n_agents, n_actions] |
| `avail_actions` | 2000 × 121 × 5 × 11 | int32 | 可用动作掩码 [episodes, max_t, n_agents, n_actions] |
| `filled` | 2000 × 121 × 1 | int64 | 填充标记（1=有效，0=无效）[episodes, max_t, 1] |
| `obs` | 2000 × 121 × 5 × 80 | float32 | 观测数据 [episodes, max_t, n_agents, obs_dim] |
| `reward` | 2000 × 121 × 1 | float32 | 奖励 [episodes, max_t, 1] |
| `state` | 2000 × 121 × 120 | float32 | 全局状态 [episodes, max_t, state_dim] |
| `terminated` | 2000 × 121 × 1 | uint8 | 终止标记 [episodes, max_t, 1] |

### MEDIUM-REPLAY 数据
#### Run: qmix_2022-04-25_01-33-31
- **Part文件数**: 3
- **总episode数**: 4,506
- **总数据大小**: 53.68 MB
- **智能体数量**: 5
- **最大时间步数**: 121
- **平均episode长度**: 49.9 步

**数据字段**:
| 字段名 | 形状 | 数据类型 | 说明 |
|--------|------|----------|------|
| `actions` | 2000 × 121 × 5 × 1 | int64 | 动作ID [episodes, max_t, n_agents] |
| `actions_onehot` | 2000 × 121 × 5 × 11 | float32 | 动作one-hot编码 [episodes, max_t, n_agents, n_actions] |
| `avail_actions` | 2000 × 121 × 5 × 11 | int32 | 可用动作掩码 [episodes, max_t, n_agents, n_actions] |
| `filled` | 2000 × 121 × 1 | int64 | 填充标记（1=有效，0=无效）[episodes, max_t, 1] |
| `obs` | 2000 × 121 × 5 × 80 | float32 | 观测数据 [episodes, max_t, n_agents, obs_dim] |
| `reward` | 2000 × 121 × 1 | float32 | 奖励 [episodes, max_t, 1] |
| `state` | 2000 × 121 × 120 | float32 | 全局状态 [episodes, max_t, state_dim] |
| `terminated` | 2000 × 121 × 1 | uint8 | 终止标记 [episodes, max_t, 1] |

**Part文件列表**:
- `part_0.h5`: 2,000 episodes, 25.60 MB
- `part_1.h5`: 2,000 episodes, 22.17 MB
- `part_2.h5`: 506 episodes, 5.91 MB

---
## 任务: 2s4z
**总episode数**: 10,173
**总数据大小**: 173.16 MB

### EXPERT 数据
#### Run: qmix_2022-04-21_01-49-45
- **Part文件数**: 1
- **总episode数**: 2,000
- **总数据大小**: 37.34 MB
- **智能体数量**: 6
- **最大时间步数**: 131
- **平均episode长度**: 50.1 步

**数据字段**:
| 字段名 | 形状 | 数据类型 | 说明 |
|--------|------|----------|------|
| `actions` | 2000 × 131 × 6 × 1 | int64 | 动作ID [episodes, max_t, n_agents] |
| `actions_onehot` | 2000 × 131 × 6 × 12 | float32 | 动作one-hot编码 [episodes, max_t, n_agents, n_actions] |
| `avail_actions` | 2000 × 131 × 6 × 12 | int32 | 可用动作掩码 [episodes, max_t, n_agents, n_actions] |
| `filled` | 2000 × 131 × 1 | int64 | 填充标记（1=有效，0=无效）[episodes, max_t, 1] |
| `obs` | 2000 × 131 × 6 × 96 | float32 | 观测数据 [episodes, max_t, n_agents, obs_dim] |
| `reward` | 2000 × 131 × 1 | float32 | 奖励 [episodes, max_t, 1] |
| `state` | 2000 × 131 × 150 | float32 | 全局状态 [episodes, max_t, state_dim] |
| `terminated` | 2000 × 131 × 1 | uint8 | 终止标记 [episodes, max_t, 1] |

### MEDIUM 数据
#### Run: qmix_2022-04-25_01-32-31
- **Part文件数**: 1
- **总episode数**: 2,000
- **总数据大小**: 31.49 MB
- **智能体数量**: 6
- **最大时间步数**: 131
- **平均episode长度**: 47.2 步

**数据字段**:
| 字段名 | 形状 | 数据类型 | 说明 |
|--------|------|----------|------|
| `actions` | 2000 × 131 × 6 × 1 | int64 | 动作ID [episodes, max_t, n_agents] |
| `actions_onehot` | 2000 × 131 × 6 × 12 | float32 | 动作one-hot编码 [episodes, max_t, n_agents, n_actions] |
| `avail_actions` | 2000 × 131 × 6 × 12 | int32 | 可用动作掩码 [episodes, max_t, n_agents, n_actions] |
| `filled` | 2000 × 131 × 1 | int64 | 填充标记（1=有效，0=无效）[episodes, max_t, 1] |
| `obs` | 2000 × 131 × 6 × 96 | float32 | 观测数据 [episodes, max_t, n_agents, obs_dim] |
| `reward` | 2000 × 131 × 1 | float32 | 奖励 [episodes, max_t, 1] |
| `state` | 2000 × 131 × 150 | float32 | 全局状态 [episodes, max_t, state_dim] |
| `terminated` | 2000 × 131 × 1 | uint8 | 终止标记 [episodes, max_t, 1] |

### MEDIUM-REPLAY 数据
#### Run: qmix_2022-04-25_01-32-31
- **Part文件数**: 4
- **总episode数**: 6,173
- **总数据大小**: 104.34 MB
- **智能体数量**: 6
- **最大时间步数**: 131
- **平均episode长度**: 53.0 步

**数据字段**:
| 字段名 | 形状 | 数据类型 | 说明 |
|--------|------|----------|------|
| `actions` | 2000 × 131 × 6 × 1 | int64 | 动作ID [episodes, max_t, n_agents] |
| `actions_onehot` | 2000 × 131 × 6 × 12 | float32 | 动作one-hot编码 [episodes, max_t, n_agents, n_actions] |
| `avail_actions` | 2000 × 131 × 6 × 12 | int32 | 可用动作掩码 [episodes, max_t, n_agents, n_actions] |
| `filled` | 2000 × 131 × 1 | int64 | 填充标记（1=有效，0=无效）[episodes, max_t, 1] |
| `obs` | 2000 × 131 × 6 × 96 | float32 | 观测数据 [episodes, max_t, n_agents, obs_dim] |
| `reward` | 2000 × 131 × 1 | float32 | 奖励 [episodes, max_t, 1] |
| `state` | 2000 × 131 × 150 | float32 | 全局状态 [episodes, max_t, state_dim] |
| `terminated` | 2000 × 131 × 1 | uint8 | 终止标记 [episodes, max_t, 1] |

**Part文件列表**:
- `part_0.h5`: 2,000 episodes, 37.22 MB
- `part_1.h5`: 2,000 episodes, 32.05 MB
- `part_2.h5`: 2,000 episodes, 32.03 MB
- `part_3.h5`: 173 episodes, 3.03 MB

---
## 任务: 3m
**总episode数**: 7,631
**总数据大小**: 13.16 MB

### EXPERT 数据
#### Run: qmix_2022-04-01_20-04-33
- **Part文件数**: 1
- **总episode数**: 2,000
- **总数据大小**: 3.36 MB
- **智能体数量**: 3
- **最大时间步数**: 61
- **平均episode长度**: 21.8 步

**数据字段**:
| 字段名 | 形状 | 数据类型 | 说明 |
|--------|------|----------|------|
| `actions` | 2000 × 61 × 3 × 1 | int64 | 动作ID [episodes, max_t, n_agents] |
| `actions_onehot` | 2000 × 61 × 3 × 9 | float32 | 动作one-hot编码 [episodes, max_t, n_agents, n_actions] |
| `avail_actions` | 2000 × 61 × 3 × 9 | int32 | 可用动作掩码 [episodes, max_t, n_agents, n_actions] |
| `filled` | 2000 × 61 × 1 | int64 | 填充标记（1=有效，0=无效）[episodes, max_t, 1] |
| `obs` | 2000 × 61 × 3 × 30 | float32 | 观测数据 [episodes, max_t, n_agents, obs_dim] |
| `reward` | 2000 × 61 × 1 | float32 | 奖励 [episodes, max_t, 1] |
| `state` | 2000 × 61 × 48 | float32 | 全局状态 [episodes, max_t, state_dim] |
| `terminated` | 2000 × 61 × 1 | uint8 | 终止标记 [episodes, max_t, 1] |

### MEDIUM 数据
#### Run: qmix_2022-04-03_12-49-45
- **Part文件数**: 1
- **总episode数**: 2,000
- **总数据大小**: 2.86 MB
- **智能体数量**: 3
- **最大时间步数**: 61
- **平均episode长度**: 26.2 步

**数据字段**:
| 字段名 | 形状 | 数据类型 | 说明 |
|--------|------|----------|------|
| `actions` | 2000 × 61 × 3 × 1 | int64 | 动作ID [episodes, max_t, n_agents] |
| `actions_onehot` | 2000 × 61 × 3 × 9 | float32 | 动作one-hot编码 [episodes, max_t, n_agents, n_actions] |
| `avail_actions` | 2000 × 61 × 3 × 9 | int32 | 可用动作掩码 [episodes, max_t, n_agents, n_actions] |
| `filled` | 2000 × 61 × 1 | int64 | 填充标记（1=有效，0=无效）[episodes, max_t, 1] |
| `obs` | 2000 × 61 × 3 × 30 | float32 | 观测数据 [episodes, max_t, n_agents, obs_dim] |
| `reward` | 2000 × 61 × 1 | float32 | 奖励 [episodes, max_t, 1] |
| `state` | 2000 × 61 × 48 | float32 | 全局状态 [episodes, max_t, state_dim] |
| `terminated` | 2000 × 61 × 1 | uint8 | 终止标记 [episodes, max_t, 1] |

### MEDIUM-REPLAY 数据
#### Run: qmix_2022-04-03_12-49-45
- **Part文件数**: 2
- **总episode数**: 3,631
- **总数据大小**: 6.94 MB
- **智能体数量**: 3
- **最大时间步数**: 61
- **平均episode长度**: 22.5 步

**数据字段**:
| 字段名 | 形状 | 数据类型 | 说明 |
|--------|------|----------|------|
| `actions` | 2000 × 61 × 3 × 1 | int64 | 动作ID [episodes, max_t, n_agents] |
| `actions_onehot` | 2000 × 61 × 3 × 9 | float32 | 动作one-hot编码 [episodes, max_t, n_agents, n_actions] |
| `avail_actions` | 2000 × 61 × 3 × 9 | int32 | 可用动作掩码 [episodes, max_t, n_agents, n_actions] |
| `filled` | 2000 × 61 × 1 | int64 | 填充标记（1=有效，0=无效）[episodes, max_t, 1] |
| `obs` | 2000 × 61 × 3 × 30 | float32 | 观测数据 [episodes, max_t, n_agents, obs_dim] |
| `reward` | 2000 × 61 × 1 | float32 | 奖励 [episodes, max_t, 1] |
| `state` | 2000 × 61 × 48 | float32 | 全局状态 [episodes, max_t, state_dim] |
| `terminated` | 2000 × 61 × 1 | uint8 | 终止标记 [episodes, max_t, 1] |

**Part文件列表**:
- `part_0.h5`: 2,000 episodes, 4.14 MB
- `part_1.h5`: 1,631 episodes, 2.80 MB

---
## 任务: 3s5z
**总episode数**: 15,529
**总数据大小**: 496.27 MB

### EXPERT 数据
#### Run: qmix_2022-04-02_15-07-12
- **Part文件数**: 1
- **总episode数**: 2,000
- **总数据大小**: 69.40 MB
- **智能体数量**: 8
- **最大时间步数**: 151
- **平均episode长度**: 60.1 步

**数据字段**:
| 字段名 | 形状 | 数据类型 | 说明 |
|--------|------|----------|------|
| `actions` | 2000 × 151 × 8 × 1 | int64 | 动作ID [episodes, max_t, n_agents] |
| `actions_onehot` | 2000 × 151 × 8 × 14 | float32 | 动作one-hot编码 [episodes, max_t, n_agents, n_actions] |
| `avail_actions` | 2000 × 151 × 8 × 14 | int32 | 可用动作掩码 [episodes, max_t, n_agents, n_actions] |
| `filled` | 2000 × 151 × 1 | int64 | 填充标记（1=有效，0=无效）[episodes, max_t, 1] |
| `obs` | 2000 × 151 × 8 × 128 | float32 | 观测数据 [episodes, max_t, n_agents, obs_dim] |
| `reward` | 2000 × 151 × 1 | float32 | 奖励 [episodes, max_t, 1] |
| `state` | 2000 × 151 × 216 | float32 | 全局状态 [episodes, max_t, state_dim] |
| `terminated` | 2000 × 151 × 1 | uint8 | 终止标记 [episodes, max_t, 1] |

### MEDIUM 数据
#### Run: qmix_2022-04-25_01-36-00
- **Part文件数**: 1
- **总episode数**: 2,000
- **总数据大小**: 62.02 MB
- **智能体数量**: 8
- **最大时间步数**: 151
- **平均episode长度**: 67.3 步

**数据字段**:
| 字段名 | 形状 | 数据类型 | 说明 |
|--------|------|----------|------|
| `actions` | 2000 × 151 × 8 × 1 | int64 | 动作ID [episodes, max_t, n_agents] |
| `actions_onehot` | 2000 × 151 × 8 × 14 | float32 | 动作one-hot编码 [episodes, max_t, n_agents, n_actions] |
| `avail_actions` | 2000 × 151 × 8 × 14 | int32 | 可用动作掩码 [episodes, max_t, n_agents, n_actions] |
| `filled` | 2000 × 151 × 1 | int64 | 填充标记（1=有效，0=无效）[episodes, max_t, 1] |
| `obs` | 2000 × 151 × 8 × 128 | float32 | 观测数据 [episodes, max_t, n_agents, obs_dim] |
| `reward` | 2000 × 151 × 1 | float32 | 奖励 [episodes, max_t, 1] |
| `state` | 2000 × 151 × 216 | float32 | 全局状态 [episodes, max_t, state_dim] |
| `terminated` | 2000 × 151 × 1 | uint8 | 终止标记 [episodes, max_t, 1] |

### MEDIUM-REPLAY 数据
#### Run: qmix_2022-04-25_01-36-00
- **Part文件数**: 6
- **总episode数**: 11,529
- **总数据大小**: 364.85 MB
- **智能体数量**: 8
- **最大时间步数**: 151
- **平均episode长度**: 53.3 步

**数据字段**:
| 字段名 | 形状 | 数据类型 | 说明 |
|--------|------|----------|------|
| `actions` | 2000 × 151 × 8 × 1 | int64 | 动作ID [episodes, max_t, n_agents] |
| `actions_onehot` | 2000 × 151 × 8 × 14 | float32 | 动作one-hot编码 [episodes, max_t, n_agents, n_actions] |
| `avail_actions` | 2000 × 151 × 8 × 14 | int32 | 可用动作掩码 [episodes, max_t, n_agents, n_actions] |
| `filled` | 2000 × 151 × 1 | int64 | 填充标记（1=有效，0=无效）[episodes, max_t, 1] |
| `obs` | 2000 × 151 × 8 × 128 | float32 | 观测数据 [episodes, max_t, n_agents, obs_dim] |
| `reward` | 2000 × 151 × 1 | float32 | 奖励 [episodes, max_t, 1] |
| `state` | 2000 × 151 × 216 | float32 | 全局状态 [episodes, max_t, state_dim] |
| `terminated` | 2000 × 151 × 1 | uint8 | 终止标记 [episodes, max_t, 1] |

**Part文件列表**:
- `part_0.h5`: 2,000 episodes, 66.30 MB
- `part_1.h5`: 2,000 episodes, 60.44 MB
- `part_2.h5`: 2,000 episodes, 62.46 MB
- `part_3.h5`: 2,000 episodes, 62.89 MB
- `part_4.h5`: 2,000 episodes, 62.94 MB
- `part_5.h5`: 1,529 episodes, 49.82 MB

---
## 任务: 5m
**总episode数**: 5,266
**总数据大小**: 24.87 MB

### EXPERT 数据
#### Run: qmix_2022-04-01_20-04-46
- **Part文件数**: 1
- **总episode数**: 2,000
- **总数据大小**: 9.47 MB
- **智能体数量**: 5
- **最大时间步数**: 91
- **平均episode长度**: 24.0 步

**数据字段**:
| 字段名 | 形状 | 数据类型 | 说明 |
|--------|------|----------|------|
| `actions` | 2000 × 91 × 5 × 1 | int64 | 动作ID [episodes, max_t, n_agents] |
| `actions_onehot` | 2000 × 91 × 5 × 11 | float32 | 动作one-hot编码 [episodes, max_t, n_agents, n_actions] |
| `avail_actions` | 2000 × 91 × 5 × 11 | int32 | 可用动作掩码 [episodes, max_t, n_agents, n_actions] |
| `filled` | 2000 × 91 × 1 | int64 | 填充标记（1=有效，0=无效）[episodes, max_t, 1] |
| `obs` | 2000 × 91 × 5 × 50 | float32 | 观测数据 [episodes, max_t, n_agents, obs_dim] |
| `reward` | 2000 × 91 × 1 | float32 | 奖励 [episodes, max_t, 1] |
| `state` | 2000 × 91 × 90 | float32 | 全局状态 [episodes, max_t, state_dim] |
| `terminated` | 2000 × 91 × 1 | uint8 | 终止标记 [episodes, max_t, 1] |

### MEDIUM 数据
#### Run: qmix_2022-04-03_12-56-49
- **Part文件数**: 1
- **总episode数**: 2,000
- **总数据大小**: 8.01 MB
- **智能体数量**: 5
- **最大时间步数**: 91
- **平均episode长度**: 26.1 步

**数据字段**:
| 字段名 | 形状 | 数据类型 | 说明 |
|--------|------|----------|------|
| `actions` | 2000 × 91 × 5 × 1 | int64 | 动作ID [episodes, max_t, n_agents] |
| `actions_onehot` | 2000 × 91 × 5 × 11 | float32 | 动作one-hot编码 [episodes, max_t, n_agents, n_actions] |
| `avail_actions` | 2000 × 91 × 5 × 11 | int32 | 可用动作掩码 [episodes, max_t, n_agents, n_actions] |
| `filled` | 2000 × 91 × 1 | int64 | 填充标记（1=有效，0=无效）[episodes, max_t, 1] |
| `obs` | 2000 × 91 × 5 × 50 | float32 | 观测数据 [episodes, max_t, n_agents, obs_dim] |
| `reward` | 2000 × 91 × 1 | float32 | 奖励 [episodes, max_t, 1] |
| `state` | 2000 × 91 × 90 | float32 | 全局状态 [episodes, max_t, state_dim] |
| `terminated` | 2000 × 91 × 1 | uint8 | 终止标记 [episodes, max_t, 1] |

### MEDIUM-REPLAY 数据
#### Run: qmix_2022-04-03_12-56-49
- **Part文件数**: 1
- **总episode数**: 1,266
- **总数据大小**: 7.40 MB
- **智能体数量**: 5
- **最大时间步数**: 91
- **平均episode长度**: 24.8 步

**数据字段**:
| 字段名 | 形状 | 数据类型 | 说明 |
|--------|------|----------|------|
| `actions` | 1266 × 91 × 5 × 1 | int64 | 动作ID [episodes, max_t, n_agents] |
| `actions_onehot` | 1266 × 91 × 5 × 11 | float32 | 动作one-hot编码 [episodes, max_t, n_agents, n_actions] |
| `avail_actions` | 1266 × 91 × 5 × 11 | int32 | 可用动作掩码 [episodes, max_t, n_agents, n_actions] |
| `filled` | 1266 × 91 × 1 | int64 | 填充标记（1=有效，0=无效）[episodes, max_t, 1] |
| `obs` | 1266 × 91 × 5 × 50 | float32 | 观测数据 [episodes, max_t, n_agents, obs_dim] |
| `reward` | 1266 × 91 × 1 | float32 | 奖励 [episodes, max_t, 1] |
| `state` | 1266 × 91 × 90 | float32 | 全局状态 [episodes, max_t, state_dim] |
| `terminated` | 1266 × 91 × 1 | uint8 | 终止标记 [episodes, max_t, 1] |

---
## 任务: 5m_vs_6m
**总episode数**: 36,608
**总数据大小**: 191.00 MB

### EXPERT 数据
#### Run: qmix_2022-04-01_20-05-08
- **Part文件数**: 1
- **总episode数**: 2,000
- **总数据大小**: 11.90 MB
- **智能体数量**: 5
- **最大时间步数**: 71
- **平均episode长度**: 28.0 步

**数据字段**:
| 字段名 | 形状 | 数据类型 | 说明 |
|--------|------|----------|------|
| `actions` | 2000 × 71 × 5 × 1 | int64 | 动作ID [episodes, max_t, n_agents] |
| `actions_onehot` | 2000 × 71 × 5 × 12 | float32 | 动作one-hot编码 [episodes, max_t, n_agents, n_actions] |
| `avail_actions` | 2000 × 71 × 5 × 12 | int32 | 可用动作掩码 [episodes, max_t, n_agents, n_actions] |
| `filled` | 2000 × 71 × 1 | int64 | 填充标记（1=有效，0=无效）[episodes, max_t, 1] |
| `obs` | 2000 × 71 × 5 × 55 | float32 | 观测数据 [episodes, max_t, n_agents, obs_dim] |
| `reward` | 2000 × 71 × 1 | float32 | 奖励 [episodes, max_t, 1] |
| `state` | 2000 × 71 × 98 | float32 | 全局状态 [episodes, max_t, state_dim] |
| `terminated` | 2000 × 71 × 1 | uint8 | 终止标记 [episodes, max_t, 1] |

### MEDIUM 数据
#### Run: qmix_2022-04-04_14-59-49
- **Part文件数**: 1
- **总episode数**: 2,000
- **总数据大小**: 7.95 MB
- **智能体数量**: 5
- **最大时间步数**: 71
- **平均episode长度**: 26.5 步

**数据字段**:
| 字段名 | 形状 | 数据类型 | 说明 |
|--------|------|----------|------|
| `actions` | 2000 × 71 × 5 × 1 | int64 | 动作ID [episodes, max_t, n_agents] |
| `actions_onehot` | 2000 × 71 × 5 × 12 | float32 | 动作one-hot编码 [episodes, max_t, n_agents, n_actions] |
| `avail_actions` | 2000 × 71 × 5 × 12 | int32 | 可用动作掩码 [episodes, max_t, n_agents, n_actions] |
| `filled` | 2000 × 71 × 1 | int64 | 填充标记（1=有效，0=无效）[episodes, max_t, 1] |
| `obs` | 2000 × 71 × 5 × 55 | float32 | 观测数据 [episodes, max_t, n_agents, obs_dim] |
| `reward` | 2000 × 71 × 1 | float32 | 奖励 [episodes, max_t, 1] |
| `state` | 2000 × 71 × 98 | float32 | 全局状态 [episodes, max_t, state_dim] |
| `terminated` | 2000 × 71 × 1 | uint8 | 终止标记 [episodes, max_t, 1] |

### MEDIUM-REPLAY 数据
#### Run: qmix_2022-04-04_14-59-49
- **Part文件数**: 17
- **总episode数**: 32,608
- **总数据大小**: 171.16 MB
- **智能体数量**: 5
- **最大时间步数**: 71
- **平均episode长度**: 21.5 步

**数据字段**:
| 字段名 | 形状 | 数据类型 | 说明 |
|--------|------|----------|------|
| `actions` | 2000 × 71 × 5 × 1 | int64 | 动作ID [episodes, max_t, n_agents] |
| `actions_onehot` | 2000 × 71 × 5 × 12 | float32 | 动作one-hot编码 [episodes, max_t, n_agents, n_actions] |
| `avail_actions` | 2000 × 71 × 5 × 12 | int32 | 可用动作掩码 [episodes, max_t, n_agents, n_actions] |
| `filled` | 2000 × 71 × 1 | int64 | 填充标记（1=有效，0=无效）[episodes, max_t, 1] |
| `obs` | 2000 × 71 × 5 × 55 | float32 | 观测数据 [episodes, max_t, n_agents, obs_dim] |
| `reward` | 2000 × 71 × 1 | float32 | 奖励 [episodes, max_t, 1] |
| `state` | 2000 × 71 × 98 | float32 | 全局状态 [episodes, max_t, state_dim] |
| `terminated` | 2000 × 71 × 1 | uint8 | 终止标记 [episodes, max_t, 1] |

**Part文件列表**:
- `part_0.h5`: 2,000 episodes, 11.43 MB
- `part_1.h5`: 2,000 episodes, 10.49 MB
- `part_10.h5`: 2,000 episodes, 11.32 MB
- `part_11.h5`: 2,000 episodes, 9.61 MB
- `part_12.h5`: 2,000 episodes, 9.40 MB
- `part_13.h5`: 2,000 episodes, 9.33 MB
- `part_14.h5`: 2,000 episodes, 9.61 MB
- `part_15.h5`: 2,000 episodes, 9.50 MB
- `part_16.h5`: 608 episodes, 2.97 MB
- `part_2.h5`: 2,000 episodes, 10.86 MB
- `part_3.h5`: 2,000 episodes, 10.83 MB
- `part_4.h5`: 2,000 episodes, 11.29 MB
- `part_5.h5`: 2,000 episodes, 10.86 MB
- `part_6.h5`: 2,000 episodes, 11.32 MB
- `part_7.h5`: 2,000 episodes, 10.36 MB
- `part_8.h5`: 2,000 episodes, 10.60 MB
- `part_9.h5`: 2,000 episodes, 11.38 MB

---
## 任务: 8m
**总episode数**: 4,718
**总数据大小**: 59.50 MB

### EXPERT 数据
#### Run: qmix_2022-04-01_20-04-54
- **Part文件数**: 1
- **总episode数**: 2,000
- **总数据大小**: 26.96 MB
- **智能体数量**: 8
- **最大时间步数**: 121
- **平均episode长度**: 25.1 步

**数据字段**:
| 字段名 | 形状 | 数据类型 | 说明 |
|--------|------|----------|------|
| `actions` | 2000 × 121 × 8 × 1 | int64 | 动作ID [episodes, max_t, n_agents] |
| `actions_onehot` | 2000 × 121 × 8 × 14 | float32 | 动作one-hot编码 [episodes, max_t, n_agents, n_actions] |
| `avail_actions` | 2000 × 121 × 8 × 14 | int32 | 可用动作掩码 [episodes, max_t, n_agents, n_actions] |
| `filled` | 2000 × 121 × 1 | int64 | 填充标记（1=有效，0=无效）[episodes, max_t, 1] |
| `obs` | 2000 × 121 × 8 × 80 | float32 | 观测数据 [episodes, max_t, n_agents, obs_dim] |
| `reward` | 2000 × 121 × 1 | float32 | 奖励 [episodes, max_t, 1] |
| `state` | 2000 × 121 × 168 | float32 | 全局状态 [episodes, max_t, state_dim] |
| `terminated` | 2000 × 121 × 1 | uint8 | 终止标记 [episodes, max_t, 1] |

### MEDIUM 数据
#### Run: qmix_2022-04-03_19-47-29
- **Part文件数**: 1
- **总episode数**: 2,000
- **总数据大小**: 21.59 MB
- **智能体数量**: 8
- **最大时间步数**: 121
- **平均episode长度**: 27.7 步

**数据字段**:
| 字段名 | 形状 | 数据类型 | 说明 |
|--------|------|----------|------|
| `actions` | 2000 × 121 × 8 × 1 | int64 | 动作ID [episodes, max_t, n_agents] |
| `actions_onehot` | 2000 × 121 × 8 × 14 | float32 | 动作one-hot编码 [episodes, max_t, n_agents, n_actions] |
| `avail_actions` | 2000 × 121 × 8 × 14 | int32 | 可用动作掩码 [episodes, max_t, n_agents, n_actions] |
| `filled` | 2000 × 121 × 1 | int64 | 填充标记（1=有效，0=无效）[episodes, max_t, 1] |
| `obs` | 2000 × 121 × 8 × 80 | float32 | 观测数据 [episodes, max_t, n_agents, obs_dim] |
| `reward` | 2000 × 121 × 1 | float32 | 奖励 [episodes, max_t, 1] |
| `state` | 2000 × 121 × 168 | float32 | 全局状态 [episodes, max_t, state_dim] |
| `terminated` | 2000 × 121 × 1 | uint8 | 终止标记 [episodes, max_t, 1] |

### MEDIUM-REPLAY 数据
#### Run: qmix_2022-04-03_19-47-29
- **Part文件数**: 1
- **总episode数**: 718
- **总数据大小**: 10.94 MB
- **智能体数量**: 8
- **最大时间步数**: 121
- **平均episode长度**: 29.0 步

**数据字段**:
| 字段名 | 形状 | 数据类型 | 说明 |
|--------|------|----------|------|
| `actions` | 718 × 121 × 8 × 1 | int64 | 动作ID [episodes, max_t, n_agents] |
| `actions_onehot` | 718 × 121 × 8 × 14 | float32 | 动作one-hot编码 [episodes, max_t, n_agents, n_actions] |
| `avail_actions` | 718 × 121 × 8 × 14 | int32 | 可用动作掩码 [episodes, max_t, n_agents, n_actions] |
| `filled` | 718 × 121 × 1 | int64 | 填充标记（1=有效，0=无效）[episodes, max_t, 1] |
| `obs` | 718 × 121 × 8 × 80 | float32 | 观测数据 [episodes, max_t, n_agents, obs_dim] |
| `reward` | 718 × 121 × 1 | float32 | 奖励 [episodes, max_t, 1] |
| `state` | 718 × 121 × 168 | float32 | 全局状态 [episodes, max_t, state_dim] |
| `terminated` | 718 × 121 × 1 | uint8 | 终止标记 [episodes, max_t, 1] |

---
## 任务: 9m_vs_10m
**总episode数**: 17,732
**总数据大小**: 333.10 MB

### EXPERT 数据
#### Run: qmix_2022-04-02_14-47-27
- **Part文件数**: 1
- **总episode数**: 2,000
- **总数据大小**: 40.26 MB
- **智能体数量**: 9
- **最大时间步数**: 141
- **平均episode长度**: 29.9 步

**数据字段**:
| 字段名 | 形状 | 数据类型 | 说明 |
|--------|------|----------|------|
| `actions` | 2000 × 141 × 9 × 1 | int64 | 动作ID [episodes, max_t, n_agents] |
| `actions_onehot` | 2000 × 141 × 9 × 16 | float32 | 动作one-hot编码 [episodes, max_t, n_agents, n_actions] |
| `avail_actions` | 2000 × 141 × 9 × 16 | int32 | 可用动作掩码 [episodes, max_t, n_agents, n_actions] |
| `filled` | 2000 × 141 × 1 | int64 | 填充标记（1=有效，0=无效）[episodes, max_t, 1] |
| `obs` | 2000 × 141 × 9 × 95 | float32 | 观测数据 [episodes, max_t, n_agents, obs_dim] |
| `reward` | 2000 × 141 × 1 | float32 | 奖励 [episodes, max_t, 1] |
| `state` | 2000 × 141 × 210 | float32 | 全局状态 [episodes, max_t, state_dim] |
| `terminated` | 2000 × 141 × 1 | uint8 | 终止标记 [episodes, max_t, 1] |

### MEDIUM 数据
#### Run: qmix_2022-04-05_15-13-31
- **Part文件数**: 1
- **总episode数**: 2,000
- **总数据大小**: 37.41 MB
- **智能体数量**: 9
- **最大时间步数**: 141
- **平均episode长度**: 33.6 步

**数据字段**:
| 字段名 | 形状 | 数据类型 | 说明 |
|--------|------|----------|------|
| `actions` | 2000 × 141 × 9 × 1 | int64 | 动作ID [episodes, max_t, n_agents] |
| `actions_onehot` | 2000 × 141 × 9 × 16 | float32 | 动作one-hot编码 [episodes, max_t, n_agents, n_actions] |
| `avail_actions` | 2000 × 141 × 9 × 16 | int32 | 可用动作掩码 [episodes, max_t, n_agents, n_actions] |
| `filled` | 2000 × 141 × 1 | int64 | 填充标记（1=有效，0=无效）[episodes, max_t, 1] |
| `obs` | 2000 × 141 × 9 × 95 | float32 | 观测数据 [episodes, max_t, n_agents, obs_dim] |
| `reward` | 2000 × 141 × 1 | float32 | 奖励 [episodes, max_t, 1] |
| `state` | 2000 × 141 × 210 | float32 | 全局状态 [episodes, max_t, state_dim] |
| `terminated` | 2000 × 141 × 1 | uint8 | 终止标记 [episodes, max_t, 1] |

### MEDIUM-REPLAY 数据
#### Run: qmix_2022-04-05_15-13-31
- **Part文件数**: 7
- **总episode数**: 13,732
- **总数据大小**: 255.43 MB
- **智能体数量**: 9
- **最大时间步数**: 141
- **平均episode长度**: 24.1 步

**数据字段**:
| 字段名 | 形状 | 数据类型 | 说明 |
|--------|------|----------|------|
| `actions` | 2000 × 141 × 9 × 1 | int64 | 动作ID [episodes, max_t, n_agents] |
| `actions_onehot` | 2000 × 141 × 9 × 16 | float32 | 动作one-hot编码 [episodes, max_t, n_agents, n_actions] |
| `avail_actions` | 2000 × 141 × 9 × 16 | int32 | 可用动作掩码 [episodes, max_t, n_agents, n_actions] |
| `filled` | 2000 × 141 × 1 | int64 | 填充标记（1=有效，0=无效）[episodes, max_t, 1] |
| `obs` | 2000 × 141 × 9 × 95 | float32 | 观测数据 [episodes, max_t, n_agents, obs_dim] |
| `reward` | 2000 × 141 × 1 | float32 | 奖励 [episodes, max_t, 1] |
| `state` | 2000 × 141 × 210 | float32 | 全局状态 [episodes, max_t, state_dim] |
| `terminated` | 2000 × 141 × 1 | uint8 | 终止标记 [episodes, max_t, 1] |

**Part文件列表**:
- `part_0.h5`: 2,000 episodes, 36.89 MB
- `part_1.h5`: 2,000 episodes, 32.96 MB
- `part_2.h5`: 2,000 episodes, 37.20 MB
- `part_3.h5`: 2,000 episodes, 37.09 MB
- `part_4.h5`: 2,000 episodes, 36.56 MB
- `part_5.h5`: 2,000 episodes, 38.88 MB
- `part_6.h5`: 1,732 episodes, 35.84 MB

---
## 数据格式说明
### H5文件结构
所有数据以HDF5格式存储，每个文件包含多个episode的轨迹数据。

### 关键字段说明
1. **obs**: 每个智能体的局部观测
2. **state**: 全局状态信息
3. **actions**: 离散动作ID
4. **actions_onehot**: 动作的one-hot编码
5. **filled**: 标记每个时间步是否有效（用于处理变长episode）
6. **reward**: 每个时间步的奖励
7. **terminated**: 标记episode是否在该时间步终止
8. **avail_actions**: 每个智能体在每个时间步的可用动作掩码

### 数据维度说明
- **episodes**: episode索引维度
- **max_t**: 最大时间步数（所有episode填充到相同长度）
- **n_agents**: 智能体数量（任务相关）
- **obs_dim**: 观测维度（任务相关）
- **state_dim**: 状态维度（任务相关）
- **n_actions**: 动作空间大小（任务相关）

### 使用filled字段处理变长episode
由于不同episode的长度不同，所有episode都被填充到`max_t`长度。
`filled`字段标记每个时间步是否有效：
- `filled[t] = 1`: 该时间步是有效的
- `filled[t] = 0`: 该时间步是填充的（无效）

在训练时，应该只使用`filled=1`的时间步。

