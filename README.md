# Learning Maximin-Fair Kidney Exchange Policies

Simplified, fully synthetic simulation of a dynamic kidney exchange system with a maximin-style fairness objective on waiting times. Includes baseline heuristics and a DQN agent.

## Environment
- Discrete time (weeks), horizon `T` (default 50)
- Two patient types: easy / hard to match
- Poisson arrivals per type, configurable rates
- Capacity `K` matches per step; success prob. higher for easy patients
- State: `[num_easy, num_hard, avg_wait_easy, avg_wait_hard, max_wait, t/T]`
- Actions (heuristics):
  - `0` efficiency (easy-first)
  - `1` longest-wait-first
  - `2` hard-first
  - `3` balanced
- Reward (soft maximin over group waits): `-log(exp(alpha * avg_wait_easy) + exp(alpha * avg_wait_hard))`

## Code layout
- `src/env.py`: simulator
- `src/heuristics.py`: matching heuristics
- `src/baselines.py`: fixed policies + evaluator
- `src/dqn.py`: DQN agent, replay buffer, training/eval
- `src/train_and_eval.py`: end-to-end train + evaluate + plots

## Setup
```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## Run training + evaluation
```bash
python -m src.train_and_eval
```
Outputs go to `results/`:
- `training_curves.png`
- `fairness_efficiency.png` (tradeoff plot RL vs baselines)
- `metrics.txt`

Config knobs are in `KidneyExchangeConfig` (environment) and `DQNConfig` (agent). Adjust arrivals, capacity, success rates, alpha, horizons, and DQN hyperparameters as needed.

## Baselines
- Always efficiency (action 0)
- Always longest-wait-first (1)
- Always hard-first (2)
- Random heuristic

## Soft maximin choice
The softmax with temperature `alpha` provides a smooth upper bound on the worse group's wait time, stabilizing RL optimization while keeping focus on maximin fairness. Lower `alpha` smooths more; higher `alpha` approaches hard max.