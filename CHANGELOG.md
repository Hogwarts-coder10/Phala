# Changelog

All notable changes to **Phala** are documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

---
## [0.4.0] - 2026-12-29

### Added
- **Actor-Critic & GAE (`phala.agents`, M26):**
  - Added shared `compute_gae(...)` with exact `terminated` vs. `truncated` bootstrapping.
  - Implemented `A2C` with GAE, entropy bonus, gradient clipping, and white-box `.explain()`.
  - Implemented `PPO` (PPO-Clip) with multi-epoch minibatch updates, `approx_kl` early stopping, `clip_fraction` tracking, and white-box `.explain()`.
  - Added `examples/a2c_cartpole.py` and `examples/ppo_cartpole.py`.
- **Deep RL Checkpoint Serialization (`phala.agents.serialization`, M27.3):**
  - Added dependency-free `.npz` + JSON metadata checkpointing (`allow_pickle=False`) with `format_version`, `agent_type`, parameter count, and tensor-shape validation; restores weights in place via `Tensor.copy_from_numpy`.
  - Added `save(path)` and `load(path)` across `PPO`, `A2C`, `REINFORCE` (including optional baseline `value_net`), and `DQN` (including `DoubleDQN` and `DuelingDQN`).
  - Added round-trip and validation tests in `tests/python/test_m27_serialization.py`.
- **Deep RL Benchmark Suite (M27.1):**
  - Added `benchmarks/bench_nn_ops.py` and `benchmarks/bench_deep_rl.py` with saved baselines under `benchmarks/results/`.

### Performance
- **Portable `matmul` Auto-Vectorization (`cpp/src/nn/tensor.cpp`, M27.2):** Added portable `PHALA_RESTRICT` (`__restrict__` / `__restrict`) and hoisted row pointers in forward `matmul` and backward `dB += A^T @ dC` without `-march=native` to preserve portable wheel compatibility.
  - **Micro-benchmarks:** `mlp_64x64_bs64_fwd` `0.8363` → `0.1811 ms` (**4.62×**), `mlp_64x64_bs32_fwd` `0.4278` → `0.1005 ms` (**4.26×**), `mlp_64x64_bs256_fwd` `3.6219` → `1.1054 ms` (**3.28×**), `mlp_64x64_bs256_mse_fwd_bwd` `5.0540` → `1.6411 ms` (**3.08×**).
  - **CartPole end-to-end:** `DQN` `1.16s` → `0.67s` (**11,704 step/s**, **1.72×**), `REINFORCE` `1.34s` → `1.15s` (**52,460 step/s**, **1.16×**), `A2C` `1.32s` → `1.17s` (**47,561 step/s**, **1.13×**), `PPO` `3.94s` → `3.29s` (**34,911 step/s**, **1.20×**).
  - **Memory & Boundary Check:** `0.72 KB` net growth (`1.34 KB` peak) across 1,000 fwd+bwd iterations; `from_numpy`/`to_numpy` transfers steady at `0.5–0.9 µs`.



## [0.3.0] - 2026-12-24

### Added
- **C++20 Neural Network & Autograd Core (`phala.nn`, M21–M22):** Dependency-free 1D/2D `Tensor`, reverse-mode autograd, dense layers, `MLP`, `Adam`, target-network sync, gradient clipping, and zero-copy NumPy views via `nanobind`.
- **Dueling & PER Autograd Ops:** Added `dueling_combine`, `weighted_mse_loss`, and `weighted_huber_loss` with finite-difference gradient checks.
- **C++20 Experience Replay (`phala.replay`, M23):** Flat contiguous SoA `ReplayBuffer` and SumTree-backed `PrioritizedReplayBuffer` with stratified sampling, explicit `set_beta()`, normalized importance-sampling weights, and separate `terminated`/`truncated` flags.
- **Deep Q-Networks (`phala.agents`, M24):** Implemented `DQN`, `DoubleDQN`, and `DuelingDQN` with optional PER, soft/hard target updates, `terminated`-only bootstrapping, and white-box `.explain()`.
- **REINFORCE (`phala.agents`, M25):** On-policy Monte Carlo policy gradient with optional value baseline, return normalization, entropy bonus, and white-box `.explain()`.
- **Examples & CI:** Added `examples/dqn_cartpole.py`, `examples/reinforce_cartpole.py`, and `cibuildwheel` multi-platform release workflow.

### Fixed
- **Autograd Memory Leak:** Replaced `std::shared_ptr` self-captures inside `backward_fn` lambdas in `cpp/src/nn/tensor.cpp` with raw non-owning `Node*` pointers to eliminate reference cycles.
- **Environment Step Unpacking:** Handled both `StepResult` objects and Gymnasium-style 5-tuples across `DQN` and `REINFORCE`.


## \[0.2.0\] — 2026-12-16

### Added

* **M10 — Linear Function Approximation & Continuous Control (`phala.features`, `phala.agents`, `phala.env`):**
  * Added C++20 continuous-state control environments (`CartPole` and `MountainCar`) with `Box` observation spaces, deterministic `Rng` seeding, and explicit `terminated` vs. `truncated` step semantics.
  * Implemented C++20 feature extractors (`FeatureExtractor`, Sutton & Barto asymmetric multi-tiling `TileCoding` with $O(m)$ sparse active tile extraction, and normalized Cartesian-grid `RBFFeatures` with optional bias term).
  * Implemented `SemiGradientSarsaLambda` with sparse active eligibility traces (`"accumulating"` and `"replacing"`), zero-copy `weights` and `eligibility_traces` NumPy views, native C++20 rollout loops (`fit_cart_pole`, `fit_mountain_car`), and white-box `.explain(state)` feature-norm and action-advantage diagnostics.
* **M9 — Training Orchestration, Multi-Seed Evaluation, Checkpoints & 3-Layer Visualization (`phala.training`, `phala.evaluation`, `phala.visualization`):**
  * Added decoupled policy evaluation (`EvalConfig`, `EvalMetrics`, `evaluate_policy`) supporting single-seed and multi-seed deterministic/stochastic rollouts, return/length statistics, and success-rate thresholds without mutating agent tables.
  * Implemented `Trainer` and `TrainerConfig` preserving native C++20 batch `.fit()` rollout throughput via automatic chunking alongside lifecycle callbacks (`Callback`, `EarlyStoppingCallback`, `EvalCallback` with best Q-table restoration, and `CheckpointCallback`).
  * Added JSON + `.npz` checkpoint persistence (`save_checkpoint`, `load_checkpoint`) with direct restoration into zero-copy C++20 buffers, plus `ExperimentTracker` for reproducible multi-seed/multi-algorithm run logging and ranking.
  * Built a 3-layer visualization suite with modular optional extras (`pip install "phala[plots]"`, `"phala[interactive]"`, or `"phala[viz]"`): zero-dependency terminal Unicode arrow/value grids (`format_policy_grid`, `format_value_grid`), headless Matplotlib (`Agg`) learning curves with $\pm 1\sigma$ confidence bands (`plot_learning_curves`), and standalone interactive Plotly HTML heatmaps and Q-value/policy overlays (`plot_value_heatmap`, `plot_gridworld_policy`).
* **M8 — Eligibility Traces, Prioritized Sweeping & Off-Policy Importance Sampling (`phala.agents`):**
  * Added backward-view eligibility trace agents `SARSALambda` and `WatkinsQLambda` with sparse active-trace tracking and `"accumulating"` / `"replacing"` modes.
  * Added `PrioritizedSweeping` with reverse predecessor graphs and max-heap Bellman error prioritization, plus `OffPolicyMonteCarloControl` with ordinary and weighted importance sampling.
* **M7 — Standalone Exploration Policies (`phala.policies`):**
  * Added decoupled C++20 action-selection policies (`RandomPolicy`, `GreedyPolicy`, `EpsilonGreedyPolicy`, `SoftmaxPolicy`) with `PolicySchedule` decay and `.explain(q_values)` entropy diagnostics.

---

## \[0.1.0\] — Initial Classical RL Release

### Added

* **M1–M6:** C++20 computational core (`phala._core` via `nanobind`), `SeedManager` / `CppRng`, `Discrete` / `Box` spaces, `TabularMDP`, `GridWorld`, `FrozenLake`, `CliffWalking`, `MultiArmedBandit`, exact Dynamic Programming solvers (`PolicyEvaluation`, `PolicyIteration`, `ValueIteration`), model-free tabular agents (`MonteCarloControl`, `SARSA`, `QLearning`, `ExpectedSARSA`, `DoubleQLearning`), model-based `DynaQ` and `NStepSARSA`, and benchmark suite.
