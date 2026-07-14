"""
Reward Noise Robustness Benchmark (Project 2)

系统评估 3 种 RL 算法在 4 种 reward 噪声类型下的鲁棒性：
  - Gaussian noise：reward += ε, ε ~ N(0, σ²)
  - Random flip：以概率 p 将 reward 替换为随机值
  - Sparse dropout：以概率 p 将 reward 置零
  - Adversarial：在关键 transition 上注入最大噪声

算法：
  - PPO (on-policy)
  - SAC (off-policy)
  - DQN (value-based, discrete actions only)

Usage:
    source ../tianxiangzhao/bin/activate
    python run_benchmark.py
"""

import os
import json
import numpy as np
import gymnasium as gym
from stable_baselines3 import PPO, SAC, DQN
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.evaluation import evaluate_policy
from stable_baselines3.common.callbacks import EvalCallback
import warnings
warnings.filterwarnings("ignore")

# ============================================================
# 配置
# ============================================================
CONFIG = {
    "envs": {
        "CartPole-v1": "discrete",
        "Pendulum-v1": "continuous",
    },
    "algorithms": {
        "PPO": {"class": PPO, "kwargs": dict(policy="MlpPolicy", verbose=0)},
        "SAC": {"class": SAC, "kwargs": dict(policy="MlpPolicy", verbose=0)},
        "DQN": {"class": DQN, "kwargs": dict(policy="MlpPolicy", verbose=0)},
    },
    "noise_types": ["gaussian", "random_flip", "sparse_dropout", "adversarial"],
    "noise_params": {
        "gaussian": ("std", [0.1, 0.5, 1.0]),
        "random_flip": ("prob", [0.1, 0.3, 0.5]),
        "sparse_dropout": ("prob", [0.1, 0.3, 0.5]),
        "adversarial": ("eps", [0.5, 1.0, 2.0]),
    },
    "total_timesteps": 20_000,
    "n_eval_episodes": 5,
    "n_seeds": 2,
    "seed": 42,
}

OUTPUT_DIR = "results"
os.makedirs(OUTPUT_DIR, exist_ok=True)


# ============================================================
# 噪声 Wrappers
# ============================================================
class GaussianNoiseWrapper(gym.Wrapper):
    """Gaussian noise: reward += ε, ε ~ N(0, σ²)"""
    def __init__(self, env, std: float = 0.1):
        super().__init__(env)
        self.std = std

    def step(self, action):
        obs, reward, terminated, truncated, info = self.env.step(action)
        reward += np.random.normal(0, self.std)
        return obs, reward, terminated, truncated, info


class RandomFlipWrapper(gym.Wrapper):
    """以概率 p 将 reward 替换为随机值（维持原 reward 的 scale）"""
    def __init__(self, env, prob: float = 0.1):
        super().__init__(env)
        self.prob = prob
        self.reward_scale = 1.0
        self.n_steps = 0
        self.reward_sum = 0.0

    def step(self, action):
        obs, reward, terminated, truncated, info = self.env.step(action)
        self.n_steps += 1
        self.reward_sum += abs(reward)
        self.reward_scale = self.reward_sum / max(self.n_steps, 1)
        if np.random.random() < self.prob:
            reward = np.random.uniform(-self.reward_scale, self.reward_scale)
        return obs, reward, terminated, truncated, info


class SparseDropoutWrapper(gym.Wrapper):
    """以概率 p 将 reward 置零（模拟稀疏奖励）"""
    def __init__(self, env, prob: float = 0.1):
        super().__init__(env)
        self.prob = prob

    def step(self, action):
        obs, reward, terminated, truncated, info = self.env.step(action)
        if np.random.random() < self.prob:
            reward = 0.0
        return obs, reward, terminated, truncated, info


class AdversarialNoiseWrapper(gym.Wrapper):
    """在 reward 上加入对抗性噪声（始终向缩小 reward 的方向加）"""
    def __init__(self, env, eps: float = 0.5):
        super().__init__(env)
        self.eps = eps

    def step(self, action):
        obs, reward, terminated, truncated, info = self.env.step(action)
        # 对抗性：始终减 reward
        reward -= self.eps * abs(reward)
        return obs, reward, terminated, truncated, info


def make_env(env_id: str, noise_type: str, noise_param: float):
    """创建带噪声的环境"""
    env = gym.make(env_id)

    if noise_type == "gaussian":
        return GaussianNoiseWrapper(env, std=noise_param)
    elif noise_type == "random_flip":
        return RandomFlipWrapper(env, prob=noise_param)
    elif noise_type == "sparse_dropout":
        return SparseDropoutWrapper(env, prob=noise_param)
    elif noise_type == "adversarial":
        return AdversarialNoiseWrapper(env, eps=noise_param)
    return env


# ============================================================
# 单个实验
# ============================================================
def run_single_experiment(
    env_id: str,
    alg_name: str,
    noise_type: str,
    noise_param: float,
    seed: int,
) -> dict:
    """运行单个 (环境, 算法, 噪声, seed) 组合"""
    run_label = f"{env_id}_{alg_name}_{noise_type}{noise_param}_s{seed}"

    # 检查：DQN 不支持连续动作空间
    act_type = CONFIG["envs"][env_id]
    if alg_name == "DQN" and act_type == "continuous":
        return None

    # 创建环境
    env = make_env(env_id, noise_type, noise_param)
    eval_env = make_env(env_id, noise_type, noise_param)

    # 创建算法
    algo_info = CONFIG["algorithms"][alg_name]
    model = algo_info["class"](
        env=env,
        seed=seed,
        tensorboard_log=f"./tensorboard/{run_label}",
        **algo_info["kwargs"],
    )

    # 训练
    try:
        model.learn(total_timesteps=CONFIG["total_timesteps"], progress_bar=False)
    except Exception as e:
        print(f"    ERROR in {run_label}: {e}")
        env.close()
        return None

    # 评估（在噪声环境下）
    noisy_rewards = []
    for _ in range(CONFIG["n_eval_episodes"]):
        obs, _ = eval_env.reset()
        done, truncated = False, False
        ep_r = 0
        while not (done or truncated):
            action, _ = model.predict(obs, deterministic=True)
            obs, r, done, truncated, _ = eval_env.step(action)
            ep_r += r
        noisy_rewards.append(ep_r)

    # 评估（干净环境）
    clean_env = gym.make(env_id)
    clean_rewards = []
    for _ in range(CONFIG["n_eval_episodes"]):
        obs, _ = clean_env.reset()
        done, truncated = False, False
        ep_r = 0
        while not (done or truncated):
            action, _ = model.predict(obs, deterministic=True)
            obs, r, done, truncated, _ = clean_env.step(action)
            ep_r += r
        clean_rewards.append(ep_r)

    env.close()
    eval_env.close()
    clean_env.close()

    return {
        "run_label": run_label,
        "env_id": env_id,
        "algorithm": alg_name,
        "noise_type": noise_type,
        "noise_param": noise_param,
        "seed": seed,
        "noisy_mean": float(np.mean(noisy_rewards)),
        "noisy_std": float(np.std(noisy_rewards)),
        "clean_mean": float(np.mean(clean_rewards)),
        "clean_std": float(np.std(clean_rewards)),
    }


# ============================================================
# 主函数
# ============================================================
def main():
    print("=" * 70)
    print("Project 2: Reward Noise Robustness Benchmark")
    print("=" * 70)

    # 统计总运行数
    total = 0
    for env_id in CONFIG["envs"]:
        act_type = CONFIG["envs"][env_id]
        algs = [a for a in CONFIG["algorithms"] if not ((a == "DQN" or a == "SAC") and act_type == "continuous")]
        if act_type == "continuous":
            algs = [a for a in algs if a not in ("DQN",)]  # DQN: discrete only
        if act_type == "discrete":
            algs = [a for a in algs if a != "SAC"]  # SAC: continuous only
        for alg_name in algs:
            for noise_type in CONFIG["noise_types"]:
                _, pv_list = CONFIG["noise_params"][noise_type]
                total += CONFIG["n_seeds"] * len(pv_list)
    print(f"Total runs: {total}")
    print()

    all_results = []
    count = 0

    for env_id in CONFIG["envs"]:
        act_type = CONFIG["envs"][env_id]
        algs = [a for a in CONFIG["algorithms"] if a != "DQN"]  # DQN: discrete only (common case)

        for alg_name in algs:
            # Skip incompatible combinations
            if alg_name == "DQN" and act_type == "continuous":
                continue
            if alg_name == "SAC" and act_type == "discrete":
                continue

            for noise_type in CONFIG["noise_types"]:
                pname, pv_list = CONFIG["noise_params"][noise_type]
                for noise_param in pv_list:
                    for seed_offset in range(CONFIG["n_seeds"]):
                        seed = CONFIG["seed"] + seed_offset
                        count += 1
                        print(f"[{count}/{total}] {env_id} | {alg_name} | {noise_type}={noise_param} | seed={seed}")

                        result = run_single_experiment(
                            env_id, alg_name, noise_type, noise_param, seed
                        )
                        if result:
                            all_results.append(result)

    # 保存
    output_path = f"{OUTPUT_DIR}/noise_benchmark_results.json"
    with open(output_path, "w") as f:
        json.dump(all_results, f, indent=2, ensure_ascii=False)

    print(f"\n{'='*70}")
    print(f"Benchmark complete! {len(all_results)} results saved to {output_path}")


if __name__ == "__main__":
    main()
