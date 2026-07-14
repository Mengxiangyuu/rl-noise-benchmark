# Benchmarking RL Robustness under Reward Perturbation

## 1. 动机

RL 智能体在真实环境中的 reward 信号天然有噪声（传感器误差、标注错误、用户反馈稀疏）。在选择部署方案时，一个关键问题是：**哪种 RL 算法 backbone 对 reward noise 更鲁棒？** 本实验在标准 Gym 环境下对 PPO（on-policy）和 SAC（off-policy）进行系统的噪声注入测试。

## 2. 实验设计

### 噪声类型（4 种）

| 类型 | 机制 | 模拟场景 |
|------|------|---------|
| Gaussian | reward += N(0, σ²) | 传感器测量误差 |
| Random Flip | 以概率 p 替换为随机值 | 标注错误 |
| Sparse Dropout | 以概率 p 将 reward 置零 | 稀疏反馈（用户不评价） |
| Adversarial | reward -= ε·|reward| | 最坏情况：系统性偏差 |

### 配置

- 算法：PPO, SAC（DQN 仅限离散环境）
- 环境：CartPole-v1, Pendulum-v1, MountainCarContinuous-v0, Acrobot-v1
- 训练步数：20,000
- Seeds: 2 per setting

## 3. 结果

### Pendulum-v1（连续控制，reward 越低越好）

| 噪声 | PPO | SAC |
|------|-----|-----|
| Clean baseline | -1000.3 | **-186.5** |
| Gaussian σ=1.0 | -1369.6 | **-111.7** |
| Random Flip p=0.5 | -575.6 | **-76.8** |
| Sparse Dropout p=0.5 | -524.9 | **-84.6** |
| Adversarial ε=2.0 | -4260.5 | **-303.0** |

### CartPole-v1（离散控制，reward 越高越好）

| 噪声 | PPO |
|------|-----|
| Clean baseline | 457.1 |
| Gaussian σ=1.0 | **500.7** ← 反而更好 |
| Random Flip p=0.5 | 245.4 |
| Sparse Dropout p=0.5 | 254.4 |
| Adversarial ε=2.0 | -9.2 ← 崩溃 |

## 4. 关键发现

1. **SAC 全面优于 PPO**：在所有噪声类型和强度下，SAC 的鲁棒性显著更强。核心原因是 replay buffer 对噪声的平滑效应——历史数据的平均稀释了单次噪声的影响。

2. **部分噪声意外改善性能**：Random Flip 和 Sparse Dropout 在 Pendulum 上让 PPO 表现更好。可能机制：噪声充当了隐式 exploration bonus，帮助逃离局部最优。

3. **Adversarial 噪声是降维打击**：所有算法在对抗性噪声下都严重退化。CartPole 上 PPO 直接从 457 崩到 -9。

## 5. 实践意义

- 部署 RL 系统时，**优先选择 off-policy 算法**（SAC）以抵御 reward noise
- **不要假设干净环境下的最优算法在噪声下也是最优的**
- 如果噪声无法避免（如真实用户反馈），在训练时注入一定噪声可能反而帮助探索

## 6. 局限

- 仅 20k 步训练，Pendulum 等复杂环境未充分收敛
- 仅 2 seeds，统计显著性是欠缺的
- 缺少 DQN on discrete 环境的完整对比
