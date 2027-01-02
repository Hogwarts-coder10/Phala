# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 V SS Karthik

"""End-to-end CartPole throughput & convergence benchmark for Phala deep RL agents."""

from __future__ import annotations

import argparse
import json
import os
import platform
import sys
import time
from pathlib import Path
from typing import Any, Callable

import numpy as np

import phala
from phala import _core
from phala.agents import (
    A2C,
    A2CConfig,
    DQN,
    DQNConfig,
    PPO,
    PPOConfig,
    REINFORCE,
    REINFORCEConfig,
)
from phala.env import CartPole


def _env_metadata() -> dict[str, Any]:
    return {
        "phala_version": str(phala.__version__),
        "phala_core_version": str(phala.core_version()),
        "cpp_standard": str(_core.cpp_standard()),
        "python": sys.version.split()[0],
        "numpy": np.__version__,
        "platform": platform.platform(),
        "processor": platform.processor() or "unknown",
        "cpu_count": os.cpu_count(),
    }


def _evaluate(agent: Any, episodes: int = 20, max_steps: int = 500) -> tuple[float, float]:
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


def _first_solved_episode(rewards: list[float], window: int = 20, target: float = 475.0) -> int | None:
    if len(rewards) < window:
        return None
    for i in range(window, len(rewards) + 1):
        if float(np.mean(rewards[i - window : i])) >= target:
            return i
    return None


def _run_agent(
    name: str,
    build_agent: Callable[[], Any],
    episodes: int,
    max_steps: int = 500,
) -> dict[str, Any]:
    env = CartPole(max_steps=max_steps)
    agent = build_agent()

    t0 = time.perf_counter()
    history = agent.fit(env, episodes=episodes, max_steps_per_episode=max_steps)
    elapsed_s = time.perf_counter() - t0

    rewards = [float(r) for r in history["episode_rewards"]]
    total_steps = int(sum(history["episode_lengths"]))
    eval_mean, eval_std = _evaluate(agent, episodes=20, max_steps=max_steps)
    solved_ep = _first_solved_episode(rewards)

    result = {
        "agent": name,
        "episodes": episodes,
        "total_steps": total_steps,
        "wall_time_s": elapsed_s,
        "steps_per_sec": total_steps / elapsed_s if elapsed_s > 0 else 0.0,
        "last_50_avg_return": float(np.mean(rewards[-50:])),
        "eval_mean": eval_mean,
        "eval_std": eval_std,
        "solved_ep_ma20_475": solved_ep,
    }
    print(
        f"  {name:14s} | {elapsed_s:6.2f}s | {result['steps_per_sec']:7.1f} step/s | "
        f"eval {eval_mean:5.1f} ± {eval_std:4.1f} | solved@{solved_ep}"
    )
    return result


def main() -> None:
    default_out = f"benchmarks/results/deep_rl_v{phala.__version__}.json"
    parser = argparse.ArgumentParser(description=f"Run Phala v{phala.__version__} deep RL benchmarks.")
    parser.add_argument("--out", type=str, default=default_out, help="Path to save JSON benchmark results.")
    args = parser.parse_args()

    print(f"=== Phala v{phala.__version__} Deep RL Baseline (CartPole) ===")
    benchmarks = [
        (
            "DQN",
            lambda: DQN(
                state_dim=4,
                num_actions=2,
                config=DQNConfig(
                    hidden_sizes=(32,),
                    seed=42,
                ),
            ),
            250,
        ),
        (
            "REINFORCE",
            lambda: REINFORCE(
                state_dim=4,
                num_actions=2,
                config=REINFORCEConfig(
                    hidden_sizes=(32,),
                    seed=42,
                ),
            ),
            300,
        ),
        (
            "A2C",
            lambda: A2C(
                state_dim=4,
                num_actions=2,
                config=A2CConfig(
                    hidden_sizes=(32,),
                    activation="tanh",
                    policy_lr=5e-3,
                    value_lr=1e-2,
                    discount_factor=0.99,
                    gae_lambda=0.95,
                    n_steps=64,
                    normalize_advantages=True,
                    entropy_coef=0.01,
                    max_grad_norm=1.0,
                    seed=42,
                ),
            ),
            300,
        ),
        (
            "PPO",
            lambda: PPO(
                state_dim=4,
                num_actions=2,
                config=PPOConfig(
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
                ),
            ),
            300,
        ),
    ]

    agent_results = [
        _run_agent(name, factory, episodes) for name, factory, episodes in benchmarks
    ]

    payload = {
        "metadata": _env_metadata(),
        "results": agent_results,
    }
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"\nSaved -> {out_path}")


if __name__ == "__main__":
    main()

