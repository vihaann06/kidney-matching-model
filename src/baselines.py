from typing import Callable, Dict, List, Tuple

import numpy as np

from .env import KidneyExchangeConfig, KidneyExchangeEnv

PolicyFn = Callable[[np.ndarray], int]


def constant_policy(action: int) -> PolicyFn:
    return lambda _obs: action


def random_policy(num_actions: int = 4, seed: int | None = None) -> PolicyFn:
    rng = np.random.default_rng(seed)
    return lambda _obs: int(rng.integers(low=0, high=num_actions))


def run_episode(env: KidneyExchangeEnv, policy: PolicyFn, seed: int | None = None) -> Dict:
    obs = env.reset(seed=seed)
    done = False
    episode_reward = 0.0
    total_matches = 0
    last_info: Dict | None = None
    while not done:
        action = policy(obs)
        obs, reward, done, info = env.step(action)
        episode_reward += reward
        total_matches += info["matches"]
        last_info = info
    assert last_info is not None
    worst_group_wait = max(last_info["avg_wait_easy"], last_info["avg_wait_hard"])
    return {"reward": episode_reward, "total_matches": total_matches, "worst_group_wait": worst_group_wait}


def evaluate_baselines(
    episodes: int = 500, config: KidneyExchangeConfig | None = None, seed: int = 123
) -> Dict[str, Dict[str, float]]:
    config = config or KidneyExchangeConfig()
    base_rng = np.random.default_rng(seed)
    policies: List[Tuple[str, PolicyFn]] = [
        ("efficiency", constant_policy(0)),
        ("longest_wait", constant_policy(1)),
        ("hard_first", constant_policy(2)),
        ("random", random_policy(seed=base_rng.integers(0, 1e9))),
    ]

    results: Dict[str, Dict[str, float]] = {}
    for name, policy in policies:
        metrics = {"reward": [], "total_matches": [], "worst_group_wait": []}
        for ep in range(episodes):
            env_seed = int(base_rng.integers(0, 1e9))
            env = KidneyExchangeEnv(config)
            ep_result = run_episode(env, policy, seed=env_seed)
            for k, v in ep_result.items():
                metrics[k].append(v)
        results[name] = {f"mean_{k}": float(np.mean(vs)) for k, vs in metrics.items()}
    return results

