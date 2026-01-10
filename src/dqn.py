from dataclasses import dataclass
from typing import Callable, Dict, List, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim

from .env import KidneyExchangeEnv


class ReplayBuffer:
    def __init__(self, capacity: int, state_dim: int):
        self.capacity = capacity
        self.state_dim = state_dim
        self.states = np.zeros((capacity, state_dim), dtype=np.float32)
        self.next_states = np.zeros((capacity, state_dim), dtype=np.float32)
        self.actions = np.zeros((capacity, 1), dtype=np.int64)
        self.rewards = np.zeros((capacity, 1), dtype=np.float32)
        self.dones = np.zeros((capacity, 1), dtype=np.float32)
        self.ptr = 0
        self.size = 0

    def add(self, state, action, reward, next_state, done):
        idx = self.ptr % self.capacity
        self.states[idx] = state
        self.actions[idx] = action
        self.rewards[idx] = reward
        self.next_states[idx] = next_state
        self.dones[idx] = float(done)
        self.ptr = (self.ptr + 1) % self.capacity
        self.size = min(self.size + 1, self.capacity)

    def sample(self, batch_size: int) -> Tuple[np.ndarray, ...]:
        idxs = np.random.randint(0, self.size, size=batch_size)
        return (
            self.states[idxs],
            self.actions[idxs],
            self.rewards[idxs],
            self.next_states[idxs],
            self.dones[idxs],
        )


class QNetwork(nn.Module):
    def __init__(self, state_dim: int, action_dim: int, hidden: int = 128):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(state_dim, hidden),
            nn.ReLU(),
            nn.Linear(hidden, hidden),
            nn.ReLU(),
            nn.Linear(hidden, action_dim),
        )

    def forward(self, x):
        return self.net(x)


@dataclass
class DQNConfig:
    gamma: float = 0.99
    lr: float = 1e-3
    batch_size: int = 64
    buffer_size: int = 50000
    start_training_after: int = 200
    target_update_freq: int = 200
    epsilon_start: float = 1.0
    epsilon_end: float = 0.05
    epsilon_decay: float = 0.995
    max_grad_norm: float = 5.0
    device: str = "cpu"


class DQNAgent:
    def __init__(self, state_dim: int, action_dim: int, config: DQNConfig | None = None):
        self.config = config or DQNConfig()
        self.q_net = QNetwork(state_dim, action_dim).to(self.config.device)
        self.target_net = QNetwork(state_dim, action_dim).to(self.config.device)
        self.target_net.load_state_dict(self.q_net.state_dict())
        self.optimizer = optim.Adam(self.q_net.parameters(), lr=self.config.lr)
        self.epsilon = self.config.epsilon_start
        self.action_dim = action_dim

    def select_action(self, state: np.ndarray, explore: bool = True) -> int:
        if explore and np.random.rand() < self.epsilon:
            return int(np.random.randint(self.action_dim))
        with torch.no_grad():
            state_t = torch.as_tensor(state, dtype=torch.float32, device=self.config.device).unsqueeze(
                0
            )
            q_values = self.q_net(state_t)
            return int(torch.argmax(q_values, dim=1).item())

    def update(self, batch: Tuple[np.ndarray, ...]) -> float:
        states, actions, rewards, next_states, dones = batch
        states_t = torch.as_tensor(states, dtype=torch.float32, device=self.config.device)
        actions_t = torch.as_tensor(actions, dtype=torch.int64, device=self.config.device)
        rewards_t = torch.as_tensor(rewards, dtype=torch.float32, device=self.config.device)
        next_states_t = torch.as_tensor(next_states, dtype=torch.float32, device=self.config.device)
        dones_t = torch.as_tensor(dones, dtype=torch.float32, device=self.config.device)

        q_values = self.q_net(states_t).gather(1, actions_t)
        with torch.no_grad():
            next_q = self.target_net(next_states_t).max(dim=1, keepdim=True)[0]
            target = rewards_t + self.config.gamma * (1 - dones_t) * next_q

        loss = nn.functional.mse_loss(q_values, target)
        self.optimizer.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(self.q_net.parameters(), self.config.max_grad_norm)
        self.optimizer.step()
        return float(loss.item())

    def decay_epsilon(self):
        self.epsilon = max(self.config.epsilon_end, self.epsilon * self.config.epsilon_decay)

    def update_target(self):
        self.target_net.load_state_dict(self.q_net.state_dict())


def train_dqn(
    env_builder: Callable[[], KidneyExchangeEnv],
    episodes: int = 800,
    config: DQNConfig | None = None,
    seed: int = 0,
) -> Tuple[DQNAgent, List[Dict]]:
    config = config or DQNConfig()
    env = env_builder()
    state_dim = env._get_state().shape[0]
    action_dim = 4
    agent = DQNAgent(state_dim, action_dim, config)
    buffer = ReplayBuffer(config.buffer_size, state_dim)
    logs: List[Dict] = []
    step_count = 0
    rng = np.random.default_rng(seed)

    for ep in range(episodes):
        env_seed = int(rng.integers(0, 1e9))
        obs = env.reset(seed=env_seed)
        done = False
        ep_reward = 0.0
        ep_matches = 0
        losses: List[float] = []

        while not done:
            action = agent.select_action(obs, explore=True)
            next_obs, reward, done, info = env.step(action)
            buffer.add(obs, action, reward, next_obs, done)
            obs = next_obs
            ep_reward += reward
            ep_matches += info["matches"]
            step_count += 1

            if buffer.size >= config.start_training_after:
                batch = buffer.sample(config.batch_size)
                loss = agent.update(batch)
                losses.append(loss)

            if step_count % config.target_update_freq == 0:
                agent.update_target()

        agent.decay_epsilon()
        logs.append(
            {
                "episode": ep,
                "reward": ep_reward,
                "matches": ep_matches,
                "loss": float(np.mean(losses)) if losses else 0.0,
                "epsilon": agent.epsilon,
            }
        )

    # Final target sync
    agent.update_target()
    return agent, logs


def evaluate_agent(
    agent: DQNAgent, env_builder: Callable[[], KidneyExchangeEnv], episodes: int = 200, seed: int = 99
) -> Dict[str, float]:
    rng = np.random.default_rng(seed)
    metrics = {"reward": [], "total_matches": [], "worst_group_wait": []}
    for _ in range(episodes):
        env = env_builder()
        env_seed = int(rng.integers(0, 1e9))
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
        metrics["reward"].append(ep_reward)
        metrics["total_matches"].append(total_matches)
        metrics["worst_group_wait"].append(max(last_info["avg_wait_easy"], last_info["avg_wait_hard"]))

    return {f"mean_{k}": float(np.mean(v)) for k, v in metrics.items()}

