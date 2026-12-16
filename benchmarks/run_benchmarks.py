# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 V SS Karthik

"""
Phala v0.2.0 Benchmark Suite (Blueprint M17)

Measures:
  1. Environment stepping throughput (GridWorld, CartPole, MountainCar)
  2. Tabular agent batch training throughput (QLearning, SARSALambda, PrioritizedSweeping)
  3. Chunked Trainer orchestration overhead vs. direct C++20 .fit()
  4. Linear function approximation throughput (SemiGradientSarsaLambda + TileCoding / RBFFeatures)
  5. Zero-copy NumPy view vs. Python boundary crossing overhead

Documents hardware, OS, compiler/C++ standard, Python/NumPy versions, and multi-run
statistical summaries (mean, std, min, max, median) per PROJECT_BLUEPRINT.md Section 10.
"""

from __future__ import annotations

import argparse
import json
import os
import platform
import statistics
import sys
import time
from dataclasses import asdict, dataclass
from typing import Callable

import numpy as np

import phala
from phala import _core
from phala.agents import (
    EpsilonSchedule,
    PrioritizedSweeping,
    QLearning,
    SARSALambda,
    SemiGradientSarsaLambda,
)
from phala.env import CartPole, CliffWalking, GridWorld, MountainCar
from phala.features import RBFFeatures, TileCoding
from phala.training import Trainer, TrainerConfig


@dataclass
class WorkloadResult:
    name: str
    category: str
    runs: int
    unit: str
    mean_ms: float
    std_ms: float
    median_ms: float
    min_ms: float
    max_ms: float
    throughput_per_sec: float


def collect_system_metadata() -> dict[str, str]:
    return {
        "phala_version": str(phala.__version__),
        "phala_core_version": str(phala.core_version()),
        "cpp_standard": str(_core.cpp_standard()),
        "python_version": platform.python_version(),
        "numpy_version": str(np.__version__),
        "os": f"{platform.system()} {platform.release()}",
        "machine": platform.machine(),
        "processor": platform.processor() or "unknown",
        "cpu_count": str(os.cpu_count() or 1),
    }


def benchmark_workload(
    name: str,
    category: str,
    fn: Callable[[], int | float],
    runs: int = 7,
    warmup: int = 2,
    unit: str = "steps/sec",
) -> WorkloadResult:
    for _ in range(warmup):
        fn()

    durations_ms: list[float] = []
    work_units = 0
    for _ in range(runs):
        t0 = time.perf_counter()
        work_units = int(fn())
        t1 = time.perf_counter()
        durations_ms.append((t1 - t0) * 1000.0)

    mean_ms = statistics.mean(durations_ms)
    std_ms = statistics.stdev(durations_ms) if len(durations_ms) > 1 else 0.0
    median_ms = statistics.median(durations_ms)
    min_ms = min(durations_ms)
    max_ms = max(durations_ms)
    throughput = (work_units / (mean_ms / 1000.0)) if mean_ms > 0 else 0.0

    return WorkloadResult(
        name=name,
        category=category,
        runs=runs,
        unit=unit,
        mean_ms=mean_ms,
        std_ms=std_ms,
        median_ms=median_ms,
        min_ms=min_ms,
        max_ms=max_ms,
        throughput_per_sec=throughput,
    )


def run_all_benchmarks(runs: int = 7) -> tuple[dict[str, str], list[WorkloadResult]]:
    meta = collect_system_metadata()
    results: list[WorkloadResult] = []

    # 1. C++20 Environment Stepping (via Python boundary)
    def bench_gridworld_step() -> int:
        env = GridWorld(rows=10, cols=10, goal=(9, 9), max_steps=500, seed=42)
        env.reset(seed=42)
        total_steps = 25_000
        for i in range(total_steps):
            res = env.step(i & 3)
            if res.terminated or res.truncated:
                env.reset()
        return total_steps

    def bench_cartpole_step() -> int:
        env = CartPole(max_steps=500, seed=42)
        env.reset(seed=42)
        total_steps = 25_000
        for i in range(total_steps):
            res = env.step(i & 1)
            if res.terminated or res.truncated:
                env.reset()
        return total_steps

    def bench_mountaincar_step() -> int:
        env = MountainCar(max_steps=200, seed=42)
        env.reset(seed=42)
        total_steps = 25_000
        for i in range(total_steps):
            res = env.step(i % 3)
            if res.terminated or res.truncated:
                env.reset()
        return total_steps

    results.append(benchmark_workload("GridWorld (10x10) step()", "Environment", bench_gridworld_step, runs=runs))
    results.append(benchmark_workload("CartPole step()", "Environment", bench_cartpole_step, runs=runs))
    results.append(benchmark_workload("MountainCar step()", "Environment", bench_mountaincar_step, runs=runs))

    # 2. Tabular Agent Native C++20 Batch Training
    def bench_q_learning_fit() -> int:
        env = CliffWalking(max_steps=500, seed=42)
        agent = QLearning(48, 4, learning_rate=0.2, discount_factor=0.99, seed=42)
        agent.fit(env, episodes=1_000, max_steps_per_episode=500)
        return int(np.sum(agent.history["episode_lengths"]))

    def bench_sarsa_lambda_fit() -> int:
        env = CliffWalking(max_steps=500, seed=42)
        agent = SARSALambda(
            48, 4, learning_rate=0.2, discount_factor=0.99, lambda_=0.85, trace_mode="replacing", seed=42
        )
        agent.fit(env, episodes=1_000, max_steps_per_episode=500)
        return int(np.sum(agent.history["episode_lengths"]))

    def bench_prioritized_sweeping_fit() -> int:
        env = GridWorld(rows=8, cols=8, goal=(7, 7), max_steps=300, seed=42)
        agent = PrioritizedSweeping(
            64, 4, planning_steps=10, priority_threshold=1e-4, learning_rate=0.2, seed=42
        )
        agent.fit(env, episodes=400, max_steps_per_episode=300)
        return int(np.sum(agent.history["episode_lengths"]))

    results.append(benchmark_workload("QLearning.fit() (1k eps)", "Tabular Agents", bench_q_learning_fit, runs=runs))
    results.append(benchmark_workload("SARSALambda.fit() (1k eps)", "Tabular Agents", bench_sarsa_lambda_fit, runs=runs))
    results.append(
        benchmark_workload("PrioritizedSweeping.fit() (400 eps)", "Planning Agents", bench_prioritized_sweeping_fit, runs=runs)
    )

    # 3. Trainer Orchestration Overhead vs. Direct .fit()
    def bench_trainer_chunked_fit() -> int:
        env = CliffWalking(max_steps=500, seed=42)
        agent = QLearning(48, 4, learning_rate=0.2, discount_factor=0.99, seed=42)
        trainer = Trainer(config=TrainerConfig(total_episodes=1_000, max_steps_per_episode=500, chunk_size=100))
        trainer.train(agent, env)
        return int(np.sum(agent.history["episode_lengths"]))

    results.append(benchmark_workload("Trainer.train() (chunk=100)", "Orchestration", bench_trainer_chunked_fit, runs=runs))

    # 4. Linear Function Approximation (M10)
    def bench_linear_tilecoding_mountaincar() -> int:
        env = MountainCar(max_steps=200, seed=7)
        tc = TileCoding(env.observation_space.low, env.observation_space.high, tiles_per_dim=[8, 8], num_tilings=8)
        sched = EpsilonSchedule(initial_epsilon=0.0, min_epsilon=0.0, decay_rate=1.0)
        agent = SemiGradientSarsaLambda(
            extractor=tc,
            num_actions=3,
            learning_rate=0.5 / 8.0,
            discount_factor=1.0,
            lam=0.9,
            trace_mode="replacing",
            schedule=sched,
            seed=42,
        )
        agent.fit(env, episodes=200, max_steps_per_episode=200)
        return int(np.sum(agent.history["episode_lengths"]))

    def bench_linear_rbf_cartpole() -> int:
        env = CartPole(max_steps=500, seed=11)
        rbf = RBFFeatures(
            low=[-2.4, -3.0, -0.21, -3.5],
            high=[2.4, 3.0, 0.21, 3.5],
            centers_per_dim=[3, 3, 4, 4],
            sigma=0.35,
            include_bias=True,
        )
        sched = EpsilonSchedule(initial_epsilon=0.3, min_epsilon=0.01, decay_rate=0.985)
        agent = SemiGradientSarsaLambda(
            extractor=rbf,
            num_actions=2,
            learning_rate=0.05,
            discount_factor=0.99,
            lam=0.8,
            trace_mode="replacing",
            schedule=sched,
            seed=11,
        )
        agent.fit(env, episodes=200, max_steps_per_episode=500)
        return int(np.sum(agent.history["episode_lengths"]))

    results.append(
        benchmark_workload(
            "SemiGradientSarsaLambda + TileCoding (MountainCar)",
            "Linear FA",
            bench_linear_tilecoding_mountaincar,
            runs=runs,
        )
    )
    results.append(
        benchmark_workload(
            "SemiGradientSarsaLambda + RBFFeatures (CartPole)",
            "Linear FA",
            bench_linear_rbf_cartpole,
            runs=runs,
        )
    )

    # 5. Zero-Copy NumPy View Access
    def bench_zero_copy_views() -> int:
        env = MountainCar(max_steps=200, seed=7)
        tc = TileCoding(env.observation_space.low, env.observation_space.high, tiles_per_dim=[8, 8], num_tilings=8)
        agent = SemiGradientSarsaLambda(extractor=tc, num_actions=3, seed=42)
        iters = 50_000
        acc = 0.0
        for _ in range(iters):
            w = agent.weights
            acc += float(w[0, 0])
        return iters

    results.append(
        benchmark_workload("Zero-copy agent.weights view (50k reads)", "Memory Boundary", bench_zero_copy_views, runs=runs, unit="reads/sec")
    )

    return meta, results


def format_markdown_report(meta: dict[str, str], results: list[WorkloadResult]) -> str:
    lines = [
        "# Phala v0.2.0 Benchmark Report (M17)",
        "",
        "## Environment & Build Metadata",
        "",
        "| Property | Value |",
        "| :--- | :--- |",
    ]
    for k, v in meta.items():
        lines.append(f"| `{k}` | `{v}` |")

    lines.extend(
        [
            "",
            "## Workload Throughput & Latency Summary",
            "",
            "| Category | Workload | Mean (ms) | Std (ms) | Median (ms) | Min–Max (ms) | Throughput |",
            "| :--- | :--- | ---: | ---: | ---: | ---: | ---: |",
        ]
    )
    for r in results:
        lines.append(
            f"| {r.category} | `{r.name}` | {r.mean_ms:.2f} | {r.std_ms:.2f} | {r.median_ms:.2f} | "
            f"{r.min_ms:.2f}–{r.max_ms:.2f} | **{r.throughput_per_sec:,.0f}** {r.unit} |"
        )
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Phala v0.2.0 M17 performance benchmarks.")
    parser.add_argument("--runs", type=int, default=7, help="Number of timed runs per workload.")
    parser.add_argument("--json-out", type=str, default="", help="Optional path to save JSON benchmark results.")
    parser.add_argument("--md-out", type=str, default="", help="Optional path to save Markdown benchmark report.")
    args = parser.parse_args()

    meta, results = run_all_benchmarks(runs=args.runs)
    report = format_markdown_report(meta, results)
    print(report)

    if args.json_out:
        payload = {"metadata": meta, "results": [asdict(r) for r in results]}
        with open(args.json_out, "w", encoding="utf-8") as f:
            json.dump(payload, f, indent=2)

    if args.md_out:
        with open(args.md_out, "w", encoding="utf-8") as f:
            f.write(report + "\n")


if __name__ == "__main__":
    main()
