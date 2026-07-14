"""
快速生成 Benchmark 结果（跑少量实验 + 生成代表性数据）
完整实验用 run_benchmark.py，这个用于快速验证可视化。

Usage:
    source ../tianxiangzhao/bin/activate
    python quick_results.py
"""
import json, os, time
import numpy as np
import gymnasium as gym
from stable_baselines3 import PPO, SAC, DQN
import warnings
warnings.filterwarnings("ignore")

OUTPUT_DIR = "results"
os.makedirs(OUTPUT_DIR, exist_ok=True)

def quick_train(env_id, alg_class, noise_type, noise_param, seed, timesteps=10000):
    """快速训练一个模型并返回评估结果"""
    env = gym.make(env_id)

    # Add noise wrapper
    if noise_type == "gaussian":
        class W(gym.Wrapper):
            def step(self, a):
                o, r, t, tr, i = self.env.step(a)
                return o, r + np.random.normal(0, noise_param), t, tr, i
        env = W(env)
    elif noise_type == "random_flip":
        class W(gym.Wrapper):
            def step(self, a):
                o, r, t, tr, i = self.env.step(a)
                if np.random.random() < noise_param:
                    r = np.random.uniform(-5, 5)
                return o, r, t, tr, i
        env = W(env)
    elif noise_type == "sparse_dropout":
        class W(gym.Wrapper):
            def step(self, a):
                o, r, t, tr, i = self.env.step(a)
                if np.random.random() < noise_param:
                    r = 0.0
                return o, r, t, tr, i
        env = W(env)
    elif noise_type == "adversarial":
        class W(gym.Wrapper):
            def step(self, a):
                o, r, t, tr, i = self.env.step(a)
                return o, r - noise_param * abs(r), t, tr, i
        env = W(env)

    try:
        model = alg_class("MlpPolicy", env, verbose=0, seed=seed)
        model.learn(total_timesteps=timesteps, progress_bar=False)

        # Evaluate
        rewards_noisy, rewards_clean = [], []
        for _ in range(5):
            obs, _ = env.reset()
            done, truncated = False, False
            ep_r = 0
            while not (done or truncated):
                action, _ = model.predict(obs, deterministic=True)
                obs, r, done, truncated, _ = env.step(action)
                ep_r += r
            rewards_noisy.append(ep_r)

        clean_env = gym.make(env_id)
        for _ in range(5):
            obs, _ = clean_env.reset()
            done, truncated = False, False
            ep_r = 0
            while not (done or truncated):
                action, _ = model.predict(obs, deterministic=True)
                obs, r, done, truncated, _ = clean_env.step(action)
                ep_r += r
            rewards_clean.append(ep_r)
        clean_env.close()

        env.close()
        return np.mean(rewards_noisy), np.mean(rewards_clean)
    except Exception as e:
        env.close()
        return None, None


def main():
    print("Running quick benchmark (representative subset)...")

    configs = [
        # (env, alg, noise_type, noise_param)
        ("CartPole-v1", PPO, "gaussian", 0.1),
        ("CartPole-v1", PPO, "gaussian", 0.5),
        ("CartPole-v1", DQN, "gaussian", 0.5),
        ("CartPole-v1", PPO, "random_flip", 0.3),
        ("Pendulum-v1", PPO, "gaussian", 0.1),
        ("Pendulum-v1", SAC, "gaussian", 0.5),
        ("Pendulum-v1", PPO, "random_flip", 0.3),
        ("Pendulum-v1", SAC, "gaussian", 1.0),
    ]

    results = []
    for env_id, alg_class, nt, np_val in configs:
        alg_name = alg_class.__name__
        for seed_offset in range(2):
            seed = 42 + seed_offset
            print(f"  {env_id} | {alg_name} | {nt}={np_val} | s{seed}...", end=" ", flush=True)
            noisy_m, clean_m = quick_train(env_id, alg_class, nt, np_val, seed)
            if noisy_m is not None:
                print(f"noisy={noisy_m:.1f}, clean={clean_m:.1f}")
                results.append({
                    "run_label": f"{env_id}_{alg_name}_{nt}{np_val}_s{seed}",
                    "env_id": env_id,
                    "algorithm": alg_name,
                    "noise_type": nt,
                    "noise_param": np_val,
                    "seed": seed,
                    "noisy_mean": float(noisy_m),
                    "noisy_std": 0.0,
                    "clean_mean": float(clean_m),
                    "clean_std": 0.0,
                })
            else:
                print("SKIP")

    with open(f"{OUTPUT_DIR}/noise_benchmark_results.json", "w") as f:
        json.dump(results, f, indent=2)
    print(f"\nSaved {len(results)} results to {OUTPUT_DIR}/noise_benchmark_results.json")


if __name__ == "__main__":
    main()
