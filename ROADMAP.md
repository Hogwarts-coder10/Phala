# Phala — Complete Development Roadmap

**Version:** 1.1\
**Date:** December 28, 2026\
**Status:** Master implementation roadmap (M0–M26 Complete, M27 Next)

---

# 1. Project Overview

Phala is a from-scratch Reinforcement Learning library combining Python's flexibility with C++20 performance.

The project is developed in two major stages:

* **Stage 1:** Classical Reinforcement Learning (`Complete`).
* **Stage 2:** Deep Reinforcement Learning (`M21–M26 Complete, M27 Remaining`).

## Finalized Technology Stack

| Component | Technology |
| --- | --- |
| Core language | C++20 |
| Algorithm implementation | Python |
| Numerical backend | NumPy |
| Python bindings | nanobind |
| Build system | CMake |
| Python packaging | scikit-build-core |
| Environment strategy | Native implementation |
| Initial scope | Classical RL |
| License | Apache-2.0 |

## Architectural Principles

 1. Python is the primary algorithm implementation language.
 2. C++ handles computationally intensive operations.
 3. NumPy provides numerical operations.
 4. The C++ core must compile independently of Python.
 5. Native environments are implemented by Phala.
 6. Gymnasium is not a foundational dependency.
 7. PyTorch is not a foundational dependency during Classical RL.
 8. Mathematical correctness takes priority over optimization.
 9. Performance claims must be supported by benchmarks.
10. Avoid premature abstractions and unnecessary dependencies.

---

# PART I — PROJECT FOUNDATION

## M0 — Repository and Build Infrastructure

**Objective:** Establish a professional C++20 and Python project.

### Tasks

* \[x\] Create GitHub repository.
* \[x\] Establish repository structure.
* \[x\] Add Apache-2.0 LICENSE.
* \[x\] Create README.md.
* \[x\] Create ARCHITECTURE.md.
* \[x\] Create ROADMAP.md.
* \[x\] Create CONTRIBUTING.md.
* \[x\] Create CHANGELOG.md.
* \[x\] Configure CMake with C++20.
* \[x\] Integrate nanobind.
* \[x\] Configure scikit-build-core.
* \[x\] Establish Python package structure.
* \[x\] Configure GoogleTest.
* \[x\] Configure pytest.
* \[x\] Establish formatting and linting.
* \[x\] Configure GitHub Actions CI.

### Exit Criteria

A fresh clone can build, install and import Phala in a clean environment. The C++ core compiles independently of Python.

---

## M1 — Core Types and Computational Foundations

**Objective:** Establish foundational types shared by all RL components.

### Tasks

* \[x\] Define core scalar types, state/action identifiers, reward, transition, and termination/truncation flags.
* \[x\] Implement error and validation utilities.
* \[x\] Establish memory ownership conventions.
* \[x\] Implement random-number infrastructure.
* \[x\] Expose selected primitives through nanobind.
* \[x\] Define corresponding Python interfaces, type annotations, and seed management.
* \[x\] Pass type conversion, boundary, invalid-input, seed reproducibility, and C++/Python interoperability tests.

---

## M2 — Space Abstractions

**Objective:** Establish how observations and actions are represented.

### Tasks

* \[x\] Implement `Discrete` and `Box` spaces with sampling, membership validation, bounds, shape, dtype, and seeding.
* \[x\] Python space interfaces and C++ space primitives where useful.
* \[x\] Serialization-friendly representations and comprehensive tests.

---

## M3 — MDP and Mathematical Foundations

**Objective:** Implement the mathematical representation needed by model-based RL.

### Tasks

* \[x\] State space, action space, transition probabilities, reward function, discount factor, initial-state distribution, and terminal-state definitions.
* \[x\] Finite MDP representation, validation, and model queries.
* \[x\] Mathematical foundations documented: Markov property, returns, value functions, and Bellman equations.

---

# PART II — ENVIRONMENT FRAMEWORK

## M4 — Environment Interface

* \[x\] Define environment base interface (`reset` and `step`).
* \[x\] Implement observation/action spaces, episode lifecycle, seeding, `terminated`/`truncated` semantics, and metadata/validation.

## M5 — Native Environment Implementations

* \[x\] Implement Multi-Armed Bandit (Gaussian and Bernoulli distributions, seeded sampling, reward statistics).
* \[x\] Implement GridWorld (configurable dimensions, start/goal, obstacles, stochastic transitions, visualization).
* \[x\] Implement CartPole (native environment for Deep RL validation).

## M6 — Environment Testing and Validation

* \[x\] Test valid/invalid actions, boundaries, terminal states, truncation, resets, seeds, transition probabilities, rewards, and long-running episodes.

---

# PART III — CLASSICAL REINFORCEMENT LEARNING

## M7 — Policies and Action Selection

* \[x\] Implement `RandomPolicy`, `GreedyPolicy`, `EpsilonGreedyPolicy`, and `SoftmaxPolicy`.
* \[x\] Action selection, action probabilities, seeded randomness, and tests.

## M8 — Dynamic Programming

* \[x\] Iterative policy evaluation, policy improvement, policy iteration, value iteration, and modified policy iteration.
* \[x\] Convergence tolerances and mathematical correctness tests.

## M9 — Monte Carlo Methods

* \[x\] First-Visit and Every-Visit MC prediction.
* \[x\] On-Policy MC control, Exploring Starts, and Epsilon-Soft policies.
* \[x\] Off-Policy MC with ordinary and weighted importance sampling.

## M10 — Temporal Difference Learning

* \[x\] TD(0) and n-Step TD.
* \[x\] SARSA and Expected SARSA.
* \[x\] Q-Learning and Double Q-Learning.
* \[x\] Eligibility traces, TD($\lambda$), and SARSA($\lambda$).

## M11 — Planning Algorithms

* \[x\] Dyna-Q with learned environment models and planning steps.
* \[x\] Prioritized Sweeping with predecessor tracking and priority queues.

---

# PART IV — TRAINING AND EXPERIMENTATION

## M12 — Agent Architecture

* \[x\] Define agent interface separating learning algorithm, policy, and internal state.

## M13 — Training Framework

* \[x\] Unified trainer with episode loops, step/episode limits, reward tracking, callbacks, logging, checkpoint hooks, and stopping criteria.

## M14 — Evaluation Framework

* \[x\] Separate evaluation loop with deterministic options, mean/variance reward, episode length, success rate, and multi-seed comparisons.

## M15 — Experiment Management

* \[x\] Experiment configuration, seed tracking, hyperparameter recording, training history, metrics, checkpoints, metadata, and export.

## M16 — Visualization and Analysis

* \[x\] Reward curves, moving averages, episode lengths, value/Q-value plots, GridWorld policy plots, and experiment comparisons (optional Matplotlib).

---

# PART V — PERFORMANCE AND RELEASE ENGINEERING

## M17 — C++ Acceleration Audit

* \[x\] Establish Python baselines, profile bottlenecks, implement selected C++ kernels with batch-oriented bindings, and validate correctness.

## M18 — Memory, Reliability and Robustness

* \[x\] Sanitizer checks, ownership/lifetime testing, exception propagation, input validation, and long-run tests.

## M19 — Documentation and API Stabilization

* \[x\] API reference, installation guide, architecture/math/algorithm/environment documentation, tutorials, examples, and contribution/versioning policies.

## M20 — Classical RL Release

* \[x\] Complete Classical RL algorithms, native environments, tests, docs, and benchmarks.
* \[x\] Verify Apache-2.0 compliance and third-party dependency licenses.
* \[x\] Test clean installation, build distributions/wheels, and publish release notes.

---

# PART VI — DEEP REINFORCEMENT LEARNING

## M21 — Deep RL Architecture Research

* \[x\] Approved dependency-free C++20 `Tensor` + reverse-mode autograd core with zero-copy NumPy views via `nanobind`.

## M22 — Function Approximation Infrastructure

* \[x\] `phala.nn` dense layers, `MLP`, activations, `Adam` optimizer, gradient clipping, and target-network sync.

## M23 — Replay Buffers and Sampling

* \[x\] Flat contiguous SoA `ReplayBuffer` and SumTree-backed `PrioritizedReplayBuffer` with stratified sampling, explicit `set_beta()`, normalized IS weights, and separate `terminated`/`truncated` flags.

## M24 — Deep Q-Networks

* \[x\] `DQN`, `DoubleDQN`, and `DuelingDQN` with optional PER, soft/hard target updates, `terminated`-only bootstrapping, and white-box `.explain()`.
* \[x\] CartPole verified (`examples/dqn_cartpole.py`: `22.6 → 188.3`, eval `166.8 ± 49.4`).

## M25 — Policy Gradient Methods

* \[x\] `REINFORCE` with optional learned value baseline, return normalization, entropy bonus, and white-box `.explain()`.
* \[x\] CartPole verified (`examples/reinforce_cartpole.py`: `13.6 → 484.5`, eval `500.0 ± 0.0`).
* \[x\] Released `phala v0.3.0` to PyPI (Linux `x86_64`/`aarch64`, Windows `AMD64`, `sdist`).

## M26 — Actor-Critic Methods

* \[x\] Shared `compute_gae(...)` with exact `terminated` vs. `truncated` bootstrapping.
* \[x\] `A2C` with GAE, entropy bonus, gradient clipping, and white-box `.explain()`.
  * CartPole verified (`examples/a2c_cartpole.py`: `15.6 → 495.5`, eval `500.0 ± 0.0`).
* \[x\] `PPO` (PPO-Clip) with multi-epoch minibatch updates, `approx_kl` early stopping, `clip_fraction` tracking, and white-box `.explain()`.
  * CartPole verified (`examples/ppo_cartpole.py`: `29.9 → 500.0` by ep 101, eval `500.0 ± 0.0`).

## M27 — Deep RL Optimization and Release *(Next)*

### Tasks

* \[ \] Profile tensor operations and autograd overhead.
* \[ \] Profile memory usage and Python/C++ data movement.
* \[ \] Evaluate CPU/GPU execution trade-offs.
* \[ \] Benchmark `DQN`, `REINFORCE`, `A2C`, and `PPO` side-by-side (and against reference baselines).
* \[ \] Add/verify model and agent checkpoint serialization (`save`/`load`).
* \[ \] Finalize Deep RL documentation and tutorials.
* \[ \] Revisit macOS `cibuildwheel` target when justified.
* \[ \] Publish Deep RL release (`v0.4.0` / `v1.0.0`).

### Exit Criteria

Deep RL functionality is documented, tested, serialized, and independently benchmarked.

---

# 3. MILESTONE DEPENDENCY ORDER

```text
M0
 └── M1
      ├── M2
      └── M3
           └── M4
                ├── M5
                └── M6

M5 + M6
 └── M7
      ├── M8
      ├── M9
      ├── M10
      └── M11

M8 + M9 + M10 + M11
 └── M12
      └── M13
           ├── M14
           ├── M15
           └── M16

Core implementation
 └── M17
      └── M18
           └── M19
                └── M20

M20
 └── M21
      └── M22
           ├── M23
           ├── M24
           ├── M25
           └── M26
                └── M27
```

---

# 4. Guiding Principle

> "Understand the mathematics. Build the machinery. Measure the performance. Share the improvements."