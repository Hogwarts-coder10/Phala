# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 V SS Karthik

"""Reproducible benchmark suite for Phala v0.1.0 (C++20 core vs. pure Python/NumPy)."""

from __future__ import annotations

import argparse
import json
import platform
import time
from dataclasses import asdict, dataclass
from typing import Any

import numpy as np

import phala
from phala.agents import (
    DoubleQLearning,
    DynaQ,
    EpsilonSchedule,
    ExpectedSARSA,
    MonteCarloControl,
    NStepSARSA,
    QLearning,
    SARSA,
)
from phala.dp import PolicyIteration, ValueIteration
from phala.env import CliffWalking, FrozenLake, GridWorld, TabularMDP


@dataclass
class DpBenchmarkRow:
    environment: str
    states: int
    actions: int
    phala_vi_ms: float
    phala_vi_iters: int
    phala_pi_ms: float
    phala_pi_iters: int
    numpy_vi_ms: float
    speedup_vs_numpy: float


@dataclass
class AgentThroughputRow:
    agent: str
    episodes: int
    total_steps: int
    wall_time_ms: float
    episodes_per_sec: float
    steps_per_sec: float
    final_50_avg_return: float


@dataclass
class DynaEfficiencyRow:
    planning_steps: int
    real_episodes: int
    episodes_to_solve: int | None
    final_10_avg_return: float
    wall_time_ms: float


def _extract_dense_mdp(mdp: TabularMDP) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Extract dense (S, A, S) transition probabilities, rewards, and (S,) terminal mask."""
    if getattr(mdp, "P", None) is not None and getattr(mdp, "R", None) is not None:
        probs = np.asarray(mdp.P, dtype=np.float64)
        rewards = np.asarray(mdp.R, dtype=np.float64)
    else:
        probs = np.asarray(mdp.cpp.transitions_view(), dtype=np.float64)
        rewards = np.asarray(mdp.cpp.rewards_view(), dtype=np.float64)
    terminal = np.array([bool(mdp.is_terminal(s)) for s in range(mdp.num_states)], dtype=bool)
    return probs, rewards, terminal

def _numpy_value_iteration(mdp: TabularMDP, theta: float = 1e-9, max_iters: int = 10000) -> tuple[np.ndarray, int]:
    """Dense NumPy Value Iteration reference for apples-to-apples timing comparison."""
    s_count = mdp.num_states
    gamma = mdp.discount_factor
    probs, rewards, terminal = _extract_dense_mdp(mdp)

    v = np.zeros(s_count, dtype=np.float64)
    expected_r = np.sum(probs * rewards, axis=2)  # (S, A)

    for it in range(1, max_iters + 1):
        v_prev = v.copy()
        q = expected_r + gamma * np.einsum("ijk,k->ij", probs, v_prev * (~terminal))
        v = np.max(q, axis=1)
        v[terminal] = 0.0
        if float(np.max(np.abs(v - v_prev))) < theta:
            return v, it
    return v, max_iters

def _pure_python_q_learning_cliff(episodes: int = 2000, max_steps: int = 300, seed: int = 42) -> tuple[float, int]:
    """Pure-Python Q-learning loop using `CliffWalking.step()` to isolate C++ rollout speedups."""
    env = CliffWalking(max_steps=max_steps, seed=seed)
    rng = np.random.default_rng(seed)
    q = np.zeros((48, 4), dtype=np.float64)
    alpha = 0.2
    gamma = 0.99
    eps = 1.0

    t0 = time.perf_counter()
    total_steps = 0
    for _ in range(episodes):
        s, _ = env.reset()
        for _ in range(max_steps):
            if rng.random() < eps:
                a = int(rng.integers(0, 4))
            else:
                a = int(np.argmax(q[s]))
            res = env.step(a)
            total_steps += 1
            bootstrap = 0.0 if res.terminated else float(np.max(q[res.observation]))
            q[s, a] += alpha * (res.reward + gamma * bootstrap - q[s, a])
            s = res.observation
            if res.done:
                break
        eps = max(0.05, eps * 0.995)
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    return elapsed_ms, total_steps


def benchmark_dp(repeats: int = 5) -> list[DpBenchmarkRow]:
    envs: list[tuple[str, TabularMDP]] = [
        ("FrozenLake (4x4, slippery)", FrozenLake(is_slippery=True, map_size=4, seed=42).mdp),
        ("CliffWalking (4x12)", CliffWalking(seed=42).mdp),
        ("GridWorld (20x20, stochastic)", GridWorld(20, 20, (0, 0), (19, 19), slip_prob=0.1, seed=42).mdp),
    ]

    rows: list[DpBenchmarkRow] = []
    for name, mdp in envs:
        # Warm-up
        vi = ValueIteration(theta=1e-9).solve(mdp)
        pi = PolicyIteration(theta=1e-9).solve(mdp)
        _numpy_value_iteration(mdp, theta=1e-9)

        vi_times: list[float] = []
        pi_times: list[float] = []
        np_times: list[float] = []

        for _ in range(repeats):
            t0 = time.perf_counter()
            vi = ValueIteration(theta=1e-9).solve(mdp)
            vi_times.append((time.perf_counter() - t0) * 1000.0)

            t0 = time.perf_counter()
            pi = PolicyIteration(theta=1e-9).solve(mdp)
            pi_times.append((time.perf_counter() - t0) * 1000.0)

            t0 = time.perf_counter()
            _numpy_value_iteration(mdp, theta=1e-9)
            np_times.append((time.perf_counter() - t0) * 1000.0)

        med_vi = float(np.median(vi_times))
        med_pi = float(np.median(pi_times))
        med_np = float(np.median(np_times))
        rows.append(
            DpBenchmarkRow(
                environment=name,
                states=mdp.num_states,
                actions=mdp.num_actions,
                phala_vi_ms=med_vi,
                phala_vi_iters=vi.iterations,
                phala_pi_ms=med_pi,
                phala_pi_iters=pi.iterations,
                numpy_vi_ms=med_np,
                speedup_vs_numpy=med_np / max(med_vi, 1e-9),
            )
        )
    return rows


def benchmark_agent_throughput(episodes: int = 2000, max_steps: int = 300) -> tuple[list[AgentThroughputRow], AgentThroughputRow]:
    sched = EpsilonSchedule(initial_epsilon=1.0, min_epsilon=0.05, decay_rate=0.995)

    factories: list[tuple[str, Any]] = [
        ("QLearning (C++ loop)", lambda: QLearning(48, 4, learning_rate=0.2, discount_factor=0.99, schedule=sched, seed=42)),
        ("SARSA (C++ loop)", lambda: SARSA(48, 4, learning_rate=0.2, discount_factor=0.99, schedule=sched, seed=42)),
        ("ExpectedSARSA (C++ loop)", lambda: ExpectedSARSA(48, 4, learning_rate=0.2, discount_factor=0.99, schedule=sched, seed=42)),
        ("DoubleQLearning (C++ loop)", lambda: DoubleQLearning(48, 4, learning_rate=0.2, discount_factor=0.99, schedule=sched, seed=42)),
        ("NStepSARSA n=4 (C++ loop)", lambda: NStepSARSA(48, 4, n_steps=4, learning_rate=0.2, discount_factor=0.99, schedule=sched, seed=42)),
        ("MonteCarloControl (C++ loop)", lambda: MonteCarloControl(48, 4, discount_factor=0.99, first_visit=True, schedule=sched, seed=42)),
        ("DynaQ k=15 (C++ loop)", lambda: DynaQ(48, 4, planning_steps=15, learning_rate=0.2, discount_factor=0.99, schedule=sched, seed=42)),
    ]

    rows: list[AgentThroughputRow] = []
    for label, make_agent in factories:
        env = CliffWalking(max_steps=max_steps, seed=42)
        agent = make_agent()

        t0 = time.perf_counter()
        agent.fit(env, episodes=episodes, max_steps_per_episode=max_steps)
        elapsed_ms = (time.perf_counter() - t0) * 1000.0

        hist = agent.history
        total_steps = int(np.sum(hist["episode_lengths"]))
        sec = max(elapsed_ms / 1000.0, 1e-9)
        rows.append(
            AgentThroughputRow(
                agent=label,
                episodes=episodes,
                total_steps=total_steps,
                wall_time_ms=elapsed_ms,
                episodes_per_sec=episodes / sec,
                steps_per_sec=total_steps / sec,
                final_50_avg_return=float(np.mean(hist["episode_returns"][-50:])),
            )
        )

    py_ms, py_steps = _pure_python_q_learning_cliff(episodes=episodes, max_steps=max_steps, seed=42)
    py_sec = max(py_ms / 1000.0, 1e-9)
    py_baseline = AgentThroughputRow(
        agent="Pure-Python Q-Learning (baseline)",
        episodes=episodes,
        total_steps=py_steps,
        wall_time_ms=py_ms,
        episodes_per_sec=episodes / py_sec,
        steps_per_sec=py_steps / py_sec,
        final_50_avg_return=0.0,
    )
    return rows, py_baseline


def benchmark_dyna_sample_efficiency(real_episodes: int = 35) -> list[DynaEfficiencyRow]:
    wall = [(1, 4), (2, 4), (3, 4), (4, 4), (5, 4), (6, 4)]
    fixed_eps = EpsilonSchedule(initial_epsilon=0.1, min_epsilon=0.1, decay_rate=1.0)

    rows: list[DynaEfficiencyRow] = []
    for k in (0, 15, 25):
        env = GridWorld(8, 8, (0, 0), (7, 7), obstacles=wall, step_reward=-0.02, slip_prob=0.0, max_steps=250, seed=5)
        agent = DynaQ(64, 4, planning_steps=k, learning_rate=0.25, discount_factor=0.99, schedule=fixed_eps, seed=21)

        t0 = time.perf_counter()
        agent.fit(env, episodes=real_episodes, max_steps_per_episode=250)
        elapsed_ms = (time.perf_counter() - t0) * 1000.0

        returns = agent.history["episode_returns"]
        solved_ep: int | None = None
        for idx in range(len(returns) - 2):
            if float(np.mean(returns[idx : idx + 3])) >= 0.65:
                solved_ep = idx + 1
                break

        rows.append(
            DynaEfficiencyRow(
                planning_steps=k,
                real_episodes=real_episodes,
                episodes_to_solve=solved_ep,
                final_10_avg_return=float(np.mean(returns[-10:])),
                wall_time_ms=elapsed_ms,
            )
        )
    return rows


def render_markdown(
    dp_rows: list[DpBenchmarkRow],
    agent_rows: list[AgentThroughputRow],
    py_baseline: AgentThroughputRow,
    dyna_rows: list[DynaEfficiencyRow],
) -> str:
    lines: list[str] = [
        f"## Phala v{phala.__version__} Benchmark Report",
        "",
        f"- **Python:** `{platform.python_version()}` | **C++ Standard:** `{phala.cpp_standard()}` | **OS/Arch:** `{platform.system()} {platform.machine()}`",
        "",
        "### 1. Dynamic Programming Solver Latency (`phala.dp` vs. NumPy)",
        "",
        "| Environment | States | Phala VI (ms) | VI Sweeps | Phala PI (ms) | PI Sweeps | NumPy VI (ms) | Speedup vs. NumPy |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for r in dp_rows:
        lines.append(
            f"| {r.environment} | {r.states} | {r.phala_vi_ms:.3f} | {r.phala_vi_iters} | "
            f"{r.phala_pi_ms:.3f} | {r.phala_pi_iters} | {r.numpy_vi_ms:.3f} | **{r.speedup_vs_numpy:.1f}x** |"
        )

    lines.extend(
        [
            "",
            "### 2. Tabular Control & Planning Rollout Throughput (`CliffWalking`, 2,000 Episodes)",
            "",
            "| Agent | Total Steps | Wall Time (ms) | Episodes / sec | Steps / sec | Final-50 Avg Return |",
            "|---|---:|---:|---:|---:|---:|",
        ]
    )
    for r in agent_rows:
        lines.append(
            f"| {r.agent} | {r.total_steps:,} | {r.wall_time_ms:.2f} | "
            f"{r.episodes_per_sec:,.0f} | {r.steps_per_sec:,.0f} | {r.final_50_avg_return:.2f} |"
        )
    q_cpp = agent_rows[0]
    speedup = py_baseline.wall_time_ms / max(q_cpp.wall_time_ms, 1e-9)
    lines.append(
        f"| {py_baseline.agent} | {py_baseline.total_steps:,} | {py_baseline.wall_time_ms:.2f} | "
        f"{py_baseline.episodes_per_sec:,.0f} | {py_baseline.steps_per_sec:,.0f} | — |"
    )
    lines.append("")
    lines.append(
        f"> Native C++20 `QLearning.fit()` runs **{speedup:.1f}x faster** than an equivalent pure-Python step loop ({q_cpp.steps_per_sec:,.0f} vs. {py_baseline.steps_per_sec:,.0f} steps/sec)."
    )

    lines.extend(
        [
            "",
            "### 3. Dyna-Q Sample Efficiency (8x8 Barrier GridWorld, 35 Real Episodes)",
            "",
            "| Planning Sweeps (`k`) | Real Episodes | Episodes to Solve (`>= 0.65`) | Final-10 Avg Return | Wall Time (ms) |",
            "|---:|---:|---:|---:|---:|",
        ]
    )
    for r in dyna_rows:
        solved_str = str(r.episodes_to_solve) if r.episodes_to_solve is not None else "Not solved"
        lines.append(
            f"| {r.planning_steps} | {r.real_episodes} | {solved_str} | {r.final_10_avg_return:.3f} | {r.wall_time_ms:.2f} |"
        )

    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Phala C++20 vs. Python/NumPy benchmarks.")
    parser.add_argument("--json", type=str, default=None, help="Optional path to write raw JSON benchmark results.")
    args = parser.parse_args()

    dp_rows = benchmark_dp()
    agent_rows, py_baseline = benchmark_agent_throughput()
    dyna_rows = benchmark_dyna_sample_efficiency()

    print(render_markdown(dp_rows, agent_rows, py_baseline, dyna_rows))

    if args.json:
        payload = {
            "version": phala.__version__,
            "cpp_standard": phala.cpp_standard(),
            "dp": [asdict(r) for r in dp_rows],
            "agents": [asdict(r) for r in agent_rows],
            "python_baseline": asdict(py_baseline),
            "dyna_efficiency": [asdict(r) for r in dyna_rows],
        }
        with open(args.json, "w", encoding="utf-8") as f:
            json.dump(payload, f, indent=2)


if __name__ == "__main__":
    main()
