import os
from pathlib import Path
from typing import Dict

import matplotlib.pyplot as plt

from .baselines import evaluate_baselines
from .dqn import DQNConfig, DQNAgent, evaluate_agent, train_dqn
from .env import KidneyExchangeConfig, KidneyExchangeEnv

RESULTS_DIR = Path(__file__).resolve().parent.parent / "results"


def make_env(config: KidneyExchangeConfig) -> KidneyExchangeEnv:
    return KidneyExchangeEnv(config)


def plot_training(logs, output_path: Path) -> None:
    episodes = [entry["episode"] for entry in logs]
    rewards = [entry["reward"] for entry in logs]
    losses = [entry["loss"] for entry in logs]
    epsilons = [entry["epsilon"] for entry in logs]

    fig, ax1 = plt.subplots(figsize=(8, 4))
    ax1.plot(episodes, rewards, label="Episode reward", color="tab:blue")
    ax1.set_xlabel("Episode")
    ax1.set_ylabel("Reward", color="tab:blue")
    ax1.tick_params(axis="y", labelcolor="tab:blue")

    ax2 = ax1.twinx()
    ax2.plot(episodes, losses, label="Loss", color="tab:red", alpha=0.6)
    ax2.plot(episodes, epsilons, label="Epsilon", color="tab:green", alpha=0.5)
    ax2.set_ylabel("Loss / Epsilon", color="tab:red")
    ax2.tick_params(axis="y", labelcolor="tab:red")

    lines, labels = ax1.get_legend_handles_labels()
    lines2, labels2 = ax2.get_legend_handles_labels()
    ax1.legend(lines + lines2, labels + labels2, loc="lower right")
    fig.tight_layout()
    fig.savefig(output_path)
    plt.close(fig)


def plot_tradeoff(results: Dict[str, Dict[str, float]], output_path: Path) -> None:
    fig, ax = plt.subplots(figsize=(6, 4))
    for name, metrics in results.items():
        fairness = metrics["mean_worst_group_wait"]
        efficiency = metrics["mean_total_matches"]
        ax.scatter(efficiency, fairness, label=name, s=60)
        ax.text(efficiency + 0.1, fairness, name)
    ax.set_xlabel("Mean total matches (efficiency)")
    ax.set_ylabel("Mean worst-group wait (fairness, lower better)")
    ax.set_title("Fairness–Efficiency Tradeoff")
    ax.grid(True, alpha=0.3)
    ax.legend()
    fig.tight_layout()
    fig.savefig(output_path)
    plt.close(fig)


def main():
    os.makedirs(RESULTS_DIR, exist_ok=True)
    config = KidneyExchangeConfig()
    dqn_config = DQNConfig()

    # Train RL agent
    agent, logs = train_dqn(lambda: make_env(config), episodes=800, config=dqn_config, seed=0)
    plot_training(logs, RESULTS_DIR / "training_curves.png")

    # Evaluate baselines
    baseline_results = evaluate_baselines(episodes=500, config=config, seed=42)

    # Evaluate agent deterministically
    rl_results = evaluate_agent(agent, lambda: make_env(config), episodes=500, seed=111)

    combined = baseline_results.copy()
    combined["dqn_rl"] = rl_results

    plot_tradeoff(combined, RESULTS_DIR / "fairness_efficiency.png")

    # Save metrics to text
    lines = []
    for name, metrics in combined.items():
        line = f"{name}: " + ", ".join(f"{k}={v:.3f}" for k, v in metrics.items())
        lines.append(line)
    (RESULTS_DIR / "metrics.txt").write_text("\n".join(lines))


if __name__ == "__main__":
    main()

