import json
from pathlib import Path
from typing import Dict, List

import matplotlib.pyplot as plt
import numpy as np

from ..baselines import evaluate_baselines
from ..dqn import DQNAgent, DQNConfig, train_dqn
from ..env import KidneyExchangeConfig, KidneyExchangeEnv

RESULTS_DIR = Path(__file__).resolve().parents[2] / "results"

ALPHA_VALUES = [0.02, 0.05, 0.1, 0.2, 0.4, 0.8]
TRAIN_EPISODES = 800
EVAL_EPISODES = 500
TRAIN_SEED = 0
EVAL_SEED = 111


def make_env(config: KidneyExchangeConfig) -> KidneyExchangeEnv:
    return KidneyExchangeEnv(config)


def evaluate_agent_metrics(
    agent: DQNAgent, config: KidneyExchangeConfig, episodes: int = EVAL_EPISODES, seed: int = EVAL_SEED
) -> Dict[str, float]:
    rng = np.random.default_rng(seed)
    metrics = {"reward": [], "total_matches": [], "worst_group_wait": [], "max_wait": []}
    for _ in range(episodes):
        env_seed = int(rng.integers(0, 1e9))
        env = make_env(config)
        obs = env.reset(seed=env_seed)
        done = False
        ep_reward = 0.0
        total_matches = 0
        last_info = None
        while not done:
            action = agent.select_action(obs, explore=False)
            obs, reward, done, info = env.step(action)
            ep_reward += reward
            total_matches += info["matches"]
            last_info = info
        assert last_info is not None
        worst_group_wait = max(last_info["avg_wait_easy"], last_info["avg_wait_hard"])
        metrics["reward"].append(ep_reward)
        metrics["total_matches"].append(total_matches)
        metrics["worst_group_wait"].append(worst_group_wait)
        metrics["max_wait"].append(last_info["max_wait"])

    return {f"mean_{k}": float(np.mean(v)) for k, v in metrics.items()}


def plot_tradeoff(results: List[Dict], output_path: Path) -> None:
    fig, ax = plt.subplots(figsize=(7, 5))
    for entry in results:
        x = entry["mean_total_matches"]
        y = entry["mean_worst_group_wait"]
        policy = entry["policy"]
        kind = entry["kind"]
        marker = {"baseline": "o", "rl_alpha": "s", "rl_maximin": "D"}.get(kind, "o")
        color = {"baseline": "gray", "rl_alpha": "tab:blue", "rl_maximin": "tab:red"}.get(
            kind, "black"
        )
        label = policy
        ax.scatter(x, y, marker=marker, color=color, s=70)
        ax.annotate(label, (x, y), textcoords="offset points", xytext=(6, 6), fontsize=9)

    ax.set_xlabel("Mean total matches (efficiency, higher better)")
    ax.set_ylabel("Mean worst-group wait (fairness, lower better)")
    ax.set_title("Fairness–Efficiency Tradeoff in Kidney Exchange")
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig(output_path)
    plt.close(fig)


def plot_alpha_curves(results: List[Dict], output_path: Path) -> None:
    alpha_points = [r for r in results if r["kind"] == "rl_alpha"]
    if not alpha_points:
        return
    alpha_points = sorted(alpha_points, key=lambda r: r["alpha"])
    alphas = [r["alpha"] for r in alpha_points]
    fairness = [r["mean_worst_group_wait"] for r in alpha_points]
    efficiency = [r["mean_total_matches"] for r in alpha_points]

    fig, ax1 = plt.subplots(figsize=(7, 4))
    ax1.plot(alphas, fairness, marker="o", color="tab:red", label="Mean worst-group wait")
    ax1.set_xlabel("Alpha (soft-group reward)")
    ax1.set_ylabel("Mean worst-group wait", color="tab:red")
    ax1.tick_params(axis="y", labelcolor="tab:red")
    ax1.grid(True, alpha=0.3)

    ax2 = ax1.twinx()
    ax2.plot(alphas, efficiency, marker="s", color="tab:blue", label="Mean total matches")
    ax2.set_ylabel("Mean total matches", color="tab:blue")
    ax2.tick_params(axis="y", labelcolor="tab:blue")

    lines, labels = ax1.get_legend_handles_labels()
    lines2, labels2 = ax2.get_legend_handles_labels()
    ax1.legend(lines + lines2, labels + labels2, loc="best")

    fig.tight_layout()
    fig.savefig(output_path)
    plt.close(fig)


def run_alpha_sweep() -> List[Dict]:
    RESULTS_DIR.mkdir(exist_ok=True)
    all_results: List[Dict] = []
    dqn_config = DQNConfig()

    # Baselines
    baseline_config = KidneyExchangeConfig(reward_mode="soft_group")
    baseline_metrics = evaluate_baselines(
        episodes=EVAL_EPISODES, config=baseline_config, seed=EVAL_SEED
    )
    for name, metrics in baseline_metrics.items():
        all_results.append(
            {
                "policy": f"baseline_{name}",
                "kind": "baseline",
                "alpha": None,
                "reward_mode": baseline_config.reward_mode,
                "mean_total_matches": metrics["mean_total_matches"],
                "mean_worst_group_wait": metrics["mean_worst_group_wait"],
                "mean_reward": metrics["mean_reward"],
                "mean_max_wait": None,
                "seed": EVAL_SEED,
                "train_episodes": 0,
            }
        )

    # RL sweep over alphas
    for alpha in ALPHA_VALUES:
        config = KidneyExchangeConfig(reward_mode="soft_group", alpha=alpha)
        agent, _logs = train_dqn(
            lambda: make_env(config), episodes=TRAIN_EPISODES, config=dqn_config, seed=TRAIN_SEED
        )
        eval_metrics = evaluate_agent_metrics(agent, config, episodes=EVAL_EPISODES, seed=EVAL_SEED)
        all_results.append(
            {
                "policy": f"dqn_alpha_{alpha}",
                "kind": "rl_alpha",
                "alpha": alpha,
                "reward_mode": config.reward_mode,
                "mean_total_matches": eval_metrics["mean_total_matches"],
                "mean_worst_group_wait": eval_metrics["mean_worst_group_wait"],
                "mean_reward": eval_metrics["mean_reward"],
                "mean_max_wait": eval_metrics.get("mean_max_wait"),
                "seed": TRAIN_SEED,
                "train_episodes": TRAIN_EPISODES,
            }
        )

    # Maximin-individual RL
    maximin_config = KidneyExchangeConfig(reward_mode="maximin_individual")
    maximin_agent, _logs = train_dqn(
        lambda: make_env(maximin_config),
        episodes=TRAIN_EPISODES,
        config=dqn_config,
        seed=TRAIN_SEED,
    )
    maximin_eval = evaluate_agent_metrics(
        maximin_agent, maximin_config, episodes=EVAL_EPISODES, seed=EVAL_SEED
    )
    all_results.append(
        {
            "policy": "dqn_maximin",
            "kind": "rl_maximin",
            "alpha": None,
            "reward_mode": maximin_config.reward_mode,
            "mean_total_matches": maximin_eval["mean_total_matches"],
            "mean_worst_group_wait": maximin_eval["mean_worst_group_wait"],
            "mean_reward": maximin_eval["mean_reward"],
            "mean_max_wait": maximin_eval.get("mean_max_wait"),
            "seed": TRAIN_SEED,
            "train_episodes": TRAIN_EPISODES,
        }
    )

    # Persist results
    with open(RESULTS_DIR / "alpha_sweep_results.json", "w", encoding="utf-8") as f:
        json.dump(all_results, f, indent=2)

    # Plots
    plot_tradeoff(all_results, RESULTS_DIR / "fairness_efficiency_frontier.png")
    plot_alpha_curves(all_results, RESULTS_DIR / "alpha_sweep_curves.png")

    # Summary table
    print("Policy\tAlpha\tMode\tMeanMatches\tMeanWorstGrpWait")
    for entry in all_results:
        print(
            f"{entry['policy']}\t{entry['alpha']}\t{entry['reward_mode']}\t"
            f"{entry['mean_total_matches']:.3f}\t{entry['mean_worst_group_wait']:.3f}"
        )

    return all_results


def main():
    run_alpha_sweep()


if __name__ == "__main__":
    main()

