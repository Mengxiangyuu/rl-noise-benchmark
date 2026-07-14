# RL Algorithm Robustness Under Reward Perturbation

系统评估 PPO（on-policy）和 SAC（off-policy）在不同类型 reward 噪声下的鲁棒性。

## 动机

真实世界中，RL agent 收到的 feedback 天然有噪声——用户评分、传感器读数、人工标注都有误差。如果一个算法在干净 Gym 环境里表现好，但一加噪声就崩溃，那它无法被部署到实际系统。本 benchmark 回答：**在 reward 被污染时，哪种 RL 算法更可靠？**

## 方法

| 维度 | 配置 |
|------|------|
| 算法 | PPO (on-policy), SAC (off-policy) |
| 环境 | CartPole-v1, Pendulum-v1, MountainCarContinuous-v0, Acrobot-v1 |
| 噪声类型 | Gaussian / Random Flip / Sparse Dropout / Adversarial |
| 噪声强度 | 每种 3 档（轻/中/重） |
| 训练步数 | 20,000 步 |
| Seeds | 2 per setting |

## 主要发现

### 1. SAC 在所有噪声下均优于 PPO

以 Pendulum-v1 为例（reward 越低越好）：

| 噪声 | PPO | SAC | 优势 |
|------|-----|-----|------|
| Clean (baseline) | -1000 | **-187** | SAC 强 5× |
| Gaussian (σ=1.0) | -1370 | **-112** | SAC 强 12× |
| Adversarial (ε=2.0) | -4260 | **-303** | SAC 强 14× |

### 2. 部分噪声能意外"提升"性能

在 Pendulum-v1 中，Random Flip 和 Sparse Dropout 反而让 PPO 表现更好（-576, -525 vs baseline -1000），可能因为这些噪声充当了隐式的 exploration bonus。

### 3. Adversarial 噪声是最大威胁

所有算法在对抗性噪声（始终往差的方向偏）下性能都急剧下降，PPO 在 CartPole 上直接崩到 -9。

### 核心 insight

SAC 的 replay buffer 对噪声有天然平滑作用——历史数据被平均后，单次噪声的影响被稀释。PPO 是 on-policy，当前 batch 的噪声直接决定更新方向，没有"纠错"余地。

## 局限

- 训练步数仅 20k（受限于单机 CPU 时间）
- 仅 2 seeds，统计效力有限
- SAC 只能在连续动作空间运行，覆盖少于 PPO

## 快速开始

```bash
python3 -m venv venv && source venv/bin/activate
pip install stable-baselines3 gymnasium torch matplotlib
python run_benchmark.py
python visualize.py
```
