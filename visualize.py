"""
可视化噪声鲁棒性 Benchmark 结果

Usage:
    source ../tianxiangzhao/bin/activate
    python visualize.py
"""

import json
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import os

RESULTS_FILE = "results/noise_benchmark_results.json"
OUTPUT_DIR = "results/figures"
os.makedirs(OUTPUT_DIR, exist_ok=True)

plt.rcParams["font.family"] = "Arial Unicode MS"
plt.rcParams["axes.unicode_minus"] = False


def load_results():
    with open(RESULTS_FILE) as f:
        return json.load(f)


def compute_robustness_score(results, env_id, alg_name, noise_type):
    """计算鲁棒性分数 = 噪声下性能 / 干净性能"""
    clean = [
        r for r in results
        if r["env_id"] == env_id and r["algorithm"] == alg_name
        and r["noise_type"] == noise_type
    ]
    if not clean:
        return {}, {}
    params = sorted(set(r["noise_param"] for r in clean))
    scores = {}
    stds = {}
    for p in params:
        p_results = [r for r in clean if r["noise_param"] == p]
        if p_results[0]["clean_mean"] != 0:
            ratios = [r["noisy_mean"] / max(r["clean_mean"], 0.01) for r in p_results]
        else:
            ratios = [0 for _ in p_results]
        scores[p] = np.mean(ratios)
        stds[p] = np.std(ratios)
    return scores, stds


def plot_robustness_heatmap(results):
    """图1：噪声鲁棒性热力图"""
    noise_types = ["gaussian", "random_flip", "sparse_dropout", "adversarial"]
    noise_labels = ["Gaussian σ=0.5", "Random Flip p=0.3", "Sparse Drop p=0.3", "Adversarial ε=1.0"]

    # 中等强度噪声
    param_idx = {"gaussian": 1, "random_flip": 1, "sparse_dropout": 1, "adversarial": 1}

    env_ids = list(set(r["env_id"] for r in results))
    env_ids.sort()
    # 只保留 PPO and SAC (DQN is optional)
    algs = ["PPO", "SAC"]

    fig, axes = plt.subplots(1, 2, figsize=(18, 6))

    for ax, alg in zip(axes, algs):
        data = []
        for env_id in env_ids:
            row = []
            for nt in noise_types:
                param = param_idx[nt]
                env_results = [
                    r for r in results
                    if r["env_id"] == env_id and r["algorithm"] == alg
                    and r["noise_type"] == nt and r["noise_param"] == param
                ]
                if env_results:
                    ratios = [
                        r["noisy_mean"] / max(abs(r["clean_mean"]), 0.01)
                        for r in env_results
                    ]
                    row.append(np.mean(ratios))
                else:
                    row.append(np.nan)
            data.append(row)

        im = ax.imshow(data, cmap="RdYlGn", vmin=0, vmax=1.2, aspect="auto")
        ax.set_xticks(range(len(noise_labels)))
        ax.set_xticklabels(noise_labels, fontsize=9, rotation=15)
        ax.set_yticks(range(len(env_ids)))
        ax.set_yticklabels(env_ids, fontsize=10)
        ax.set_title(f"{alg} — Normalized Performance", fontsize=13, fontweight="bold")

        # 标数值
        for i in range(len(env_ids)):
            for j in range(len(noise_labels)):
                if not np.isnan(data[i][j]):
                    color = "white" if data[i][j] < 0.4 else "black"
                    ax.text(j, i, f"{data[i][j]:.2f}", ha="center", va="center", fontsize=10, color=color, fontweight="bold")

        plt.colorbar(im, ax=ax, shrink=0.8, label="Noisy/Clean Reward Ratio")

    fig.suptitle("RL Algorithm Robustness Under Reward Perturbations", fontsize=15, fontweight="bold", y=1.02)
    plt.tight_layout()
    plt.savefig(f"{OUTPUT_DIR}/robustness_heatmap.png", dpi=150, bbox_inches="tight")
    plt.close()
    print("Saved: robustness_heatmap.png")


def plot_noise_degradation(results):
    """图2：噪声强度递增下的性能退化曲线"""
    fig, axes = plt.subplots(2, 3, figsize=(18, 10))
    axes = axes.flatten()

    noise_info = [
        ("gaussian", "std", "Gaussian: Reward + N(0, σ²)", [0.0, 0.1, 0.5, 1.0]),
        ("random_flip", "prob", "Random Flip: P(random reward) = p", [0.0, 0.1, 0.3, 0.5]),
        ("sparse_dropout", "prob", "Sparse Dropout: P(reward→0) = p", [0.0, 0.1, 0.3, 0.5]),
        ("adversarial", "eps", "Adversarial: r ← r - ε·|r|", [0.0, 0.5, 1.0, 2.0]),
    ]

    # Pick the first continuous env and first discrete env
    env_pick = ["Pendulum-v1", "CartPole-v1"]
    colors = {"PPO": "#E74C3C", "SAC": "#3498DB", "DQN": "#2ECC71"}

    for idx, (nt, param_name, title, param_values) in enumerate(noise_info):
        ax = axes[idx]
        for env_id in env_pick:
            for alg in ["PPO", "SAC", "DQN"]:
                means, stds = [], []
                for pv in param_values:
                    env_results = [
                        r for r in results
                        if r["env_id"] == env_id and r["algorithm"] == alg
                        and r["noise_type"] == nt and r["noise_param"] == pv
                    ]
                    if not env_results and pv == 0.0:
                        # baseline = clean
                        env_results = [
                            r for r in results
                            if r["env_id"] == env_id and r["algorithm"] == alg
                            and r["noise_type"] == "gaussian" and r["noise_param"] == 0.1
                        ]
                    if env_results:
                        rewards = [r["noisy_mean"] for r in env_results]
                        means.append(np.mean(rewards))
                        stds.append(np.std(rewards))
                    else:
                        means.append(np.nan)
                        stds.append(np.nan)

                if not all(np.isnan(m) for m in means):
                    label = f"{alg} ({env_id})"
                    ax.errorbar(param_values, means, yerr=stds, label=label,
                               color=colors[alg], marker="o" if env_id == env_pick[0] else "s",
                               markersize=6, linewidth=1.5, capsize=3, alpha=0.8)

        ax.set_xlabel(param_name, fontsize=10)
        ax.set_ylabel("Avg Episode Reward", fontsize=10)
        ax.set_title(title, fontsize=12, fontweight="bold")
        ax.legend(fontsize=7)
        ax.grid(alpha=0.3)

    # Hide extra subplot
    axes[-1].set_visible(False)

    fig.suptitle("Performance Degradation with Increasing Noise Intensity", fontsize=15, fontweight="bold", y=1.02)
    plt.tight_layout()
    plt.savefig(f"{OUTPUT_DIR}/noise_degradation.png", dpi=150, bbox_inches="tight")
    plt.close()
    print("Saved: noise_degradation.png")


def main():
    results = load_results()
    print(f"Loaded {len(results)} benchmark results\n")

    plot_robustness_heatmap(results)
    plot_noise_degradation(results)

    print(f"\nAll figures saved to {OUTPUT_DIR}/")


if __name__ == "__main__":
    main()
