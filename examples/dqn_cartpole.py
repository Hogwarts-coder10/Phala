# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 V SS Karthik

"""
Train and evaluate a Double Dueling DQN on CartPole using pure C++20 'phala.nn' and 'phala.replay'.
"""

from __future__ import annotations

import numpy as np

from phala.agents import DQNConfig, DuelingDQN
from phala.env import CartPole


def evaluate(agent: DuelingDQN, episodes: int = 20, max_steps: int = 500) -> tuple[float, float]:
    env = CartPole(max_steps=max_steps)
    returns: list[float] = []
    for ep in range(episodes):
        obs, _ = env.reset(seed=10_000 + ep)
        total = 0.0
        for _ in range(max_steps):
            action = agent.predict(obs, deterministic=True)
            step_res = env.step(action)
            if hasattr(step_res, "observation"):
                obs = step_res.observation
                reward = step_res.reward
                terminated = step_res.terminated
                truncated = step_res.truncated
            else:
                obs, reward, terminated, truncated, _= step_res

            total += float(reward)
            if terminated or truncated:
                break
        returns.append(total)
    return float(np.mean(returns)), float(np.std(returns))


def main() -> None:
    env = CartPole(max_steps=500)
    cfg = DQNConfig(
        hidden_sizes=(64, 64),
        activation="relu",
        learning_rate=1e-3,
        discount_factor=0.99,
        batch_size=64,
        buffer_capacity=20_000,
        learning_starts=500,
        train_freq=1,
        target_update_interval=1,  # ignored when tau < 1.0
        tau=0.005,                 # soft Polyak update every step
        epsilon_start=1.0,
        epsilon_end=0.05,
        epsilon_decay_steps=4_000,
        loss_type="huber",
        huber_delta=1.0,
        max_grad_norm=10.0,
        double_dqn=True,
        dueling=True,
        prioritized=False,
        seed=42,
    )
    episodes = 350
    agent = DuelingDQN(state_dim=4, num_actions=2, config=cfg)
    episodes = 250
    history = agent.fit(env, episodes=episodes, max_steps_per_episode=500)        
    rewards = history["episode_rewards"]
    for i in range(0, len(rewards), 50):
        chunk = rewards[i : i + 50]
        print(f"Episodes {i + 1:>3}-{i + len(chunk):>3}: avg return = {np.mean(chunk):.1f}")
    tail_avg = float(np.mean(history["episode_rewards"][-20:]))
    eval_mean, eval_std = evaluate(agent, episodes=20)
    print(f"Train last-20 avg return: {tail_avg:.1f}")
    print(f"Eval (20 eps) mean return: {eval_mean:.1f} +/- {eval_std:.1f}")

    # White-box inspection on a slightly tilted pole state
    sample_state = [0.0, 0.0, 0.05, 0.2]
    info = agent.explain(sample_state)
    print("\n--- White-Box Explanation ---")
    print(f"State:        {info['state']}")
    print(f"V(s):         {info['state_value']:.4f}")
    print(f"A(s, a):      {[round(a, 4) for a in info['advantages']]}")
    print(f"Q(s, a):      {[round(q, 4) for q in info['q_values']]}")
    print(f"Greedy action: {info['greedy_action']} (0=left, 1=right)")


if __name__ == "__main__":
    main()

