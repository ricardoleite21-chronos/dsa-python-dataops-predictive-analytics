"""Q-learning em ambiente puramente fictício de priorização (nenhuma ação real)."""

from pathlib import Path

import numpy as np
import pandas as pd

# Estado = (fila baixa/alta, risco baixo/alto). Ações: monitorar / priorizar.
# Penalidade de custo de priorização e perda de SLA, dinâmica simulada explícita.


def transition(state, action, rng):
    queue, risk = state // 2, state % 2
    breach_prob = np.clip(0.08 + 0.22 * queue + 0.40 * risk - 0.26 * action, 0.01, 0.95)
    breach = rng.random() < breach_prob
    reward = -4 * float(breach) - 0.65 * action
    next_queue = int(rng.random() < (0.25 + 0.4 * queue - 0.20 * action))
    next_risk = int(rng.random() < (0.30 + 0.22 * risk))
    return next_queue * 2 + next_risk, reward, int(breach)


def train(seed=2023, steps=16000):
    rng = np.random.default_rng(seed)
    q = np.zeros((4, 2))
    state = 0
    for i in range(steps):
        eps = max(0.05, 0.45 * (1 - i / steps))
        action = (
            int(rng.integers(2)) if rng.random() < eps else int(np.argmax(q[state]))
        )
        nxt, reward, _ = transition(state, action, rng)
        q[state, action] += 0.08 * (reward + 0.9 * q[nxt].max() - q[state, action])
        state = nxt
    return q


def assess(policy, seed, episodes=200, length=40):
    rng = np.random.default_rng(seed)
    rewards = []
    breaches = 0
    priorities = 0
    for _ in range(episodes):
        state = int(rng.integers(4))
        total = 0.0
        for _ in range(length):
            action = policy(state)
            state, reward, breach = transition(state, action, rng)
            total += reward
            breaches += breach
            priorities += action
        rewards.append(total)
    return {
        "mean_episode_reward": float(np.mean(rewards)),
        "std_episode_reward": float(np.std(rewards)),
        "breach_rate": breaches / (episodes * length),
        "priority_rate": priorities / (episodes * length),
    }


def run_rl(output, seed=2023):
    out = Path(output)
    out.mkdir(parents=True, exist_ok=True)
    q = train(seed)
    policy = np.argmax(q, axis=1)
    pd.DataFrame(
        {
            "state": range(4),
            "monitor_q": q[:, 0],
            "prioritize_q": q[:, 1],
            "action": policy,
        }
    ).to_csv(out / "rl_policy.csv", index=False)
    # Seed distinto do treinamento. Mesma semente por política para comparabilidade.
    return {
        "environment": "synthetic MDP, not connected to infrastructure",
        "training_steps": 16000,
        "evaluation_episodes": 200,
        "episode_length": 40,
        "policies": {
            "monitor_only": assess(lambda s: 0, seed + 1),
            "prioritize_all": assess(lambda s: 1, seed + 1),
            "risk_based": assess(lambda s: int(s % 2), seed + 1),
            "q_learning": assess(lambda s: int(policy[s]), seed + 1),
        },
    }
