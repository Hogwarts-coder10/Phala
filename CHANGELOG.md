# Changelog

All notable changes to **Phala** will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

### Added
- **M7 — Standalone Exploration Policies & Agent Composition (`phala.policies`):**
  - Implemented C++20 `RandomPolicy` (uniform random sampling), `GreedyPolicy` (deterministic argmax with uniform random tie-breaking), `EpsilonGreedyPolicy` (static or decayed $\epsilon$), and `SoftmaxPolicy` (max-shift stabilized Boltzmann exploration with static or decayed temperature $\tau$).
  - Added unified `PolicySchedule` (`ParameterSchedule` in C++) supporting exponential and linear episode decay across exploration parameters, plus `BasePolicy.explain(q_values)` returning greedy action, full action probability vector, and Shannon policy entropy.
  - Wired optional `policy: BasePolicy | None = None` composition into all C++20 and Python tabular control and planning agents (`MonteCarloControl`, `SARSA`, `QLearning`, `ExpectedSARSA`, `DoubleQLearning`, `NStepSARSA`, and `DynaQ`), exposing `behavior_policy` while preserving backward compatibility with `EpsilonSchedule` defaults.
  - Updated `ExpectedSARSA` and `.explain(state)` diagnostics to compute expected bootstrap targets and policy probabilities directly from the attached `Policy`, and added C++ (`test_policies.cpp`) and Python (`tests/python/test_policies.py`) test suites.

## [0.1.0] - 2026-12-09

### Added
- **M1 — C++20 Core Primitives & Deterministic PRNG:**
  - Implemented `phala::core` types, `StepFlags`, validation utilities, version metadata (`0.1.0`), and `SplitMix64 + Xoshiro256**` deterministic `Rng`.
  - Exposed `CppRng`, `SeedManager`, `StepFlags`, and `StepResult` to Python via `nanobind` (`phala._core`).
- **M2 — Environments & Tabular MDP Engine:**
  - Implemented `TabularMDP` with sparse outgoing transition adjacency caching and classic environments (`GridWorld`, `FrozenLake`, `CliffWalking`, `MultiArmedBandit`, `MdpEnvironment`) with explicit `terminated` vs. `truncated` semantics.
- **M3 — Exact Dynamic Programming Solvers (`phala.dp`):**
  - Implemented C++20 `PolicyEvaluation`, `PolicyIteration`, and Gauss-Seidel `ValueIteration` with zero-copy NumPy views and `.explain(state)` Bellman branch decomposition.
- **M4 — Model-Free Tabular Control Agents (`phala.agents`):**
  - Implemented C++20 `MonteCarloControl` (first-visit & every-visit), `SARSA`, `QLearning`, `ExpectedSARSA`, and `DoubleQLearning` with native C++ rollout loops, pure-Python `Environment` fallback, and `.explain(state)` diagnostics.
- **M5 — Multi-Step TD & Dyna-Q Planning (`phala.agents`):**
  - Implemented C++20 `NStepSARSA` (ring buffer with terminal/truncated tail flushing) and `DynaQ` (direct Q-learning + empirical tabular world model + $k$ simulated planning sweeps per step) with zero-copy `.learned_model` views and model-augmented `.explain(state)`.
- **M6 — Documentation, Benchmarks & Packaging:**
  - Added reproducible benchmark suite (`benchmarks/run_benchmarks.py`, `benchmarks/README.md`), walkthrough example (`examples/whitebox_walkthrough.py`), `README.md`, and `phala_architecture.md`.
