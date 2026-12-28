# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 V SS Karthik

"""Train and evaluate PPO-Clip (with GAE) on CartPole using pure C++20 `phala.nn`."""

from __future__ import annotations

import numpy as np

from phala.agents import PPO, PPOConfig
from phala.env import CartPole


def evaluate(agent: PPO, episodes: int = 20, max_steps: int = 500) -> tuple[float, float]:
    env = CartPole(max_steps=max_steps)
    returns: list[float] = []
    for ep in range(episodes):
        res = env.reset(seed=10_000 + ep)
        obs = res[0] if isinstance(res, tuple) else getattr(res, "observation", res)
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
                obs, reward, terminated, truncated, _ = step_res
            total += float(reward)
            if terminated or truncated:
                break
        returns.append(total)
    return float(np.mean(returns)), float(np.std(returns))


def main() -> None:
    env = CartPole(max_steps=500)
    cfg = PPOConfig(
        hidden_sizes=(32,),
        activation="tanh",
        policy_lr=3e-3,
        value_lr=1e-2,
        discount_factor=0.99,
        gae_lambda=0.95,
        clip_eps=0.2,
        rollout_steps=256,
        update_epochs=4,
        minibatch_size=64,
        normalize_advantages=True,
        entropy_coef=0.01,
        target_kl=0.03,
        max_grad_norm=1.0,
        seed=42,
    )

    agent = PPO(state_dim=4, num_actions=2, config=cfg)
    history = agent.fit(env, episodes=300, max_steps_per_episode=500)

    rewards = history["episode_rewards"]
    for i in range(0, len(rewards), 50):
        chunk = rewards[i : i + 50]
        print(f"Episodes {i + 1:>3}-{i + len(chunk):>3}: avg return = {np.mean(chunk):.1f}")

    eval_mean, eval_std = evaluate(agent, episodes=20)
    print(f"Eval (20 eps) mean return: {eval_mean:.1f} +/- {eval_std:.1f}")
    print(f"Mean approx KL:    {np.mean(history['approx_kl']):.5f}")
    print(f"Mean clip frac:    {np.mean(history['clip_fractions']):.4f}")

    info = agent.explain([0.0, 0.0, 0.05, 0.2])
    print("\n--- White-Box Explanation ---")
    print(f"State:        {info['state']}")
    print(f"V(s) critic:  {info['state_value']:.4f}")
    print(f"Action probs: {[round(p, 4) for p in info['action_probs']]}")
    print(f"Entropy:      {info['entropy']:.4f}")
    print(f"Greedy action: {info['greedy_action']} (0=left, 1=right)")


if __name__ == "__main__":
    main()
