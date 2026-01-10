from dataclasses import dataclass
from typing import Dict, List, Tuple

import numpy as np

from . import heuristics


@dataclass
class KidneyExchangeConfig:
    horizon: int = 50
    capacity: int = 5
    lambda_easy: float = 3.0
    lambda_hard: float = 1.0
    success_easy: float = 0.9
    success_hard: float = 0.5

    # Reward shaping / fairness control
    # - "soft_group": smooth approximation to max(avg_wait_easy, avg_wait_hard)
    # - "maximin_individual": maximin-style objective on the worst-off individual wait
    reward_mode: str = "soft_group"
    alpha: float = 0.1  # used for soft_group; ignored for maximin_individual

    seed: int | None = None


class KidneyExchangeEnv:
    """Simplified kidney exchange simulator with discrete matching actions.

    State: [num_easy_waiting, num_hard_waiting, avg_wait_easy, avg_wait_hard, max_wait, t/T]
    Actions: choose among discrete matching heuristics (defined in heuristics.choose_patients)
    """

    def __init__(self, config: KidneyExchangeConfig | None = None):
        self.config = config or KidneyExchangeConfig()
        self.rng = np.random.default_rng(self.config.seed)
        self.easy_waiting: List[int] = []
        self.hard_waiting: List[int] = []
        self.t: int = 0
        self.total_matches: int = 0

    def reset(self, seed: int | None = None) -> np.ndarray:
        if seed is not None:
            self.rng = np.random.default_rng(seed)
        self.easy_waiting.clear()
        self.hard_waiting.clear()
        self.t = 0
        self.total_matches = 0
        # Initial arrivals
        self._simulate_arrivals()
        return self._get_state()

    def step(self, action: int) -> Tuple[np.ndarray, float, bool, Dict]:
        self.t += 1
        self._increment_waiting_times()
        self._simulate_arrivals()
        matches, attempts = self._apply_action(action)
        self.total_matches += matches

        obs = self._get_state()
        reward = self._compute_reward(obs)
        done = self.t >= self.config.horizon

        info = {
            "t": self.t,
            "matches": matches,
            "attempts": attempts,
            "easy_waiting": len(self.easy_waiting),
            "hard_waiting": len(self.hard_waiting),
            "avg_wait_easy": float(obs[2]),
            "avg_wait_hard": float(obs[3]),
            "max_wait": float(obs[4]),
            "reward_mode": self.config.reward_mode,
        }
        return obs, reward, done, info

    # Internal helpers
    def _simulate_arrivals(self) -> None:
        new_easy = self.rng.poisson(self.config.lambda_easy)
        new_hard = self.rng.poisson(self.config.lambda_hard)
        self.easy_waiting.extend([0] * int(new_easy))
        self.hard_waiting.extend([0] * int(new_hard))

    def _increment_waiting_times(self) -> None:
        self.easy_waiting = [w + 1 for w in self.easy_waiting]
        self.hard_waiting = [w + 1 for w in self.hard_waiting]

    def _apply_action(self, action: int) -> Tuple[int, int]:
        selection = heuristics.choose_patients(
            action, self.easy_waiting, self.hard_waiting, self.config.capacity
        )
        success_indices: Dict[str, List[int]] = {"easy": [], "hard": []}
        matches = 0

        for patient_type, idx in selection:
            prob = self.config.success_easy if patient_type == "easy" else self.config.success_hard
            if self.rng.random() < prob:
                matches += 1
                success_indices[patient_type].append(idx)

        # Remove matched patients (descending indices to maintain correctness)
        for key, indices in success_indices.items():
            target_list = self.easy_waiting if key == "easy" else self.hard_waiting
            for idx in sorted(indices, reverse=True):
                target_list.pop(idx)

        return matches, len(selection)

    def _get_state(self) -> np.ndarray:
        avg_easy = float(np.mean(self.easy_waiting)) if self.easy_waiting else 0.0
        avg_hard = float(np.mean(self.hard_waiting)) if self.hard_waiting else 0.0
        max_wait = float(max(self.easy_waiting + self.hard_waiting)) if (
            self.easy_waiting or self.hard_waiting
        ) else 0.0
        state = np.array(
            [
                len(self.easy_waiting),
                len(self.hard_waiting),
                avg_easy,
                avg_hard,
                max_wait,
                self.t / self.config.horizon,
            ],
            dtype=np.float32,
        )
        return state

    def _compute_reward(self, state: np.ndarray) -> float:
        """Compute reward according to config.reward_mode.

        Modes:
        - "soft_group": numerically stable soft-max approximation of max(avg_wait_easy, avg_wait_hard),
          scaled by 1/alpha so alpha controls smoothness (alpha->inf approaches max).
        - "maximin_individual": maximin-style objective; penalize worst-off individual wait time.
        """
        mode = self.config.reward_mode

        if mode == "maximin_individual":
            waits = self.easy_waiting + self.hard_waiting
            if not waits:
                return 0.0
            worst_wait = max(waits)
            return -float(worst_wait)

        # Default: soft max over group-average waits
        avg_easy, avg_hard = float(state[2]), float(state[3])
        alpha = float(self.config.alpha)

        # If alpha is non-positive, fall back to hard max (avoids division by 0)
        if alpha <= 0.0:
            return -float(max(avg_easy, avg_hard))

        # Numerically stable log-sum-exp:
        # soft_max = (1/alpha) * log(exp(alpha*avg_easy) + exp(alpha*avg_hard))
        a_easy = alpha * avg_easy
        a_hard = alpha * avg_hard
        m = max(a_easy, a_hard)
        soft_max = (m + np.log(np.exp(a_easy - m) + np.exp(a_hard - m))) / alpha
        return -float(soft_max)
