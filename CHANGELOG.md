# Changelog

All notable changes to **Phala** will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

### Added
- **M0 — Project Infrastructure:**
  - Initial repository structure, `Apache-2.0` `LICENSE`, `README.md`, `ARCHITECTURE.md`, `ROADMAP.md`, `CONTRIBUTING.md`, and `CHANGELOG.md`.
  - Standalone C++20 static library (`phala_core`) with zero Python, NumPy, or `nanobind` dependencies.
  - `nanobind` integration module (`phala._core`) and `scikit-build-core` packaging (`pyproject.toml`).
  - GoogleTest (`cpp/tests/test_core.cpp`) and `pytest` (`tests/python/test_import.py`) test suites.
  - GitHub Actions CI workflow verifying independent C++ and Python builds.

### Added
- **M1 — Core Types and Computational Foundations:**
  - Added C++20 fixed-width primitive aliases (`u8`–`u64`, `i32`, `i64`, `f32`, `f64`, `usize`) and RL domain types (`Scalar`, `StateId`, `ActionId`, `Seed`, `StepFlags`, `DiscreteTransition`) in `phala/core/types.hpp`.
  - Added C++20 input and probability validation helpers in `phala/core/validation.hpp`.
  - Implemented deterministic C++20 `Rng` with `spawn()` stream splitting in `phala/random/rng.hpp` and `cpp/src/random/rng.cpp`.
  - Exposed `StepFlags`, `DiscreteTransition`, and `CppRng` to `phala._core` via `nanobind`.
  - Added Python core types (`StepResult`, `Transition`), validators (`validate_seed`, `validate_finite`, `validate_probability`, `validate_discount_factor`, `validate_probability_distribution`, `validate_shape`), and `SeedManager` independent RNG stream orchestration in `phala.core`.
  - Added GoogleTest (`test_m1_core.cpp`) and `pytest` (`test_m1_core.py`) unit test suites.
  
  ### Added
- **M2 — Environments, Spaces, and Classical MDPs:**
  - Added C++20 `DiscreteSpace` and `BoxSpace` abstractions in `phala/env/space.hpp` and Python `Space`, `Discrete`, and `Box` spaces in `phala.env.spaces`.
  - Added C++20 `DiscreteEnvironment` interface (`phala/env/environment.hpp`) and Python `Environment` ABC (`phala.env.base`) separating `terminated` and `truncated` flags.
  - Implemented flat-storage `TabularMDP` and `MdpEnvironment` in C++20 (`phala/env/tabular_mdp.hpp`, `cpp/src/env/tabular_mdp.cpp`) with absorbing terminal self-loop validation, `branches()` inspection, and zero-copy `(S, A, S)` NumPy `ndarray` views via `nanobind`.
  - Implemented canonical benchmark environments (`MultiArmedBandit`, `GridWorld`, `FrozenLake`, `CliffWalking`) in C++20 (`phala/env/classic.hpp`, `cpp/src/env/classic.cpp`) and Python (`phala.env.classic`), each exposing exact `TabularMDP` dynamics where applicable.
  - Added GoogleTest (`test_m2_env.cpp`) and `pytest` (`test_m2_env.py`) unit test suites.

  ### Added
- **M3 — Dynamic Programming Solvers & White-Box Explainability:**
  - Added C++20 DP result and white-box diagnostic structures (`SolverStatus`, `ActionContribution`, `ActionBreakdown`, `StateExplanation`, `DpSolution`) in `phala/dp/dp_types.hpp`.
  - Implemented C++20 `evaluate_policy`, `evaluate_deterministic_policy`, `policy_iteration`, `value_iteration`, and `explain_state` in `phala/dp/solvers.hpp` and `cpp/src/dp/solvers.cpp` with cached sparse transition adjacency sweeps.
  - Exposed DP solvers, `explain_state`, and zero-copy NumPy views (`values_view`, `q_values_view`, `policy_view`, `policy_probs_view`) to `phala._core` via `nanobind`.
  - Added Python `BaseDpSolver`, `PolicyEvaluation`, `PolicyIteration`, and `ValueIteration` classes in `phala.dp` with `.predict(state)` and `.explain(state)` white-box Bellman diagnostics.
  - Added GoogleTest (`test_m3_dp.cpp`) and `pytest` (`test_m3_dp.py`) test suites.

  ### Added
- **M4 — Model-Free Tabular Control & White-Box Explainability:**
  - Added C++20 exploration scheduling (`EpsilonSchedule` with exponential and linear decay), training telemetry (`TrainingHistory`), and empirical state explanation structs (`TabularActionInfo`, `TabularStateExplanation`) in `phala/agents/agent_types.hpp`.
  - Implemented C++20 `BaseTabularAgent`, `MonteCarloAgent` (first-visit and every-visit), `SarsaAgent`, `QLearningAgent`, `ExpectedSarsaAgent`, and `DoubleQLearningAgent` in `phala/agents/tabular_agents.hpp` and `cpp/src/agents/tabular_agents.cpp`.
  - Exposed M4 agents, native C++ environment `fit_*` dispatchers, `explain_state`, and zero-copy `(S, A)` NumPy views (`q_table_view`, `visit_counts_view`, `q_table_a_view`, `q_table_b_view`) to `phala._core` via `nanobind`.
  - Added Python `BaseTabularAgent`, `EpsilonSchedule`, `MonteCarloControl`, `SARSA`, `QLearning`, `ExpectedSARSA`, and `DoubleQLearning` in `phala.agents` supporting both native C++ environment rollouts and custom pure-Python `Environment` subclasses.
  - Added GoogleTest (`test_m4_agents.cpp`) and `pytest` (`test_m4_agents.py`) test suites.

### Added
- **M5 — Multi-Step TD & Dyna-Q Planning Agents:**
  - Implemented C++20 `NStepSarsaAgent` (circular trajectory buffer with clean terminal/truncated tail flushing) and `DynaQAgent` (direct Q-learning + empirical tabular world model + $k$ simulated planning sweeps per step) in `phala/agents/planning_agents.hpp` and `cpp/src/agents/planning_agents.cpp`.
  - Added white-box world-model inspection (`LearnedTransitionInfo`, `DynaQStateExplanation`, `explain_dyna_state`) exposing learned next-state, reward, and termination predictions alongside action Q-values.
  - Exposed `CppNStepSarsaAgent`, `CppDynaQAgent`, and zero-copy learned-model NumPy views (`model_known_view`, `model_next_state_view`, `model_reward_view`, `model_terminated_view`) to `phala._core` via `nanobind`.
  - Added Python `NStepSARSA` and `DynaQ` wrappers in `phala.agents.planning` supporting both native C++ environment rollouts and custom pure-Python `Environment` subclasses.
  - Added GoogleTest (`test_m5_planning.cpp`) and `pytest` (`test_m5_planning.py`) test suites.
