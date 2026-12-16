# Phala System Architecture (`v0.2.0`)

> **Build openly. Understand deeply. Embed anywhere.**

**Phala** (`v0.2.0`) is a hybrid **C++20 + Python** Reinforcement Learning library built around a strict separation between mathematical models, interactive environments, standalone exploration policies, learning agents, training/evaluation orchestration, and white-box diagnostics.

---

## 1. High-Level Architectural Layers

```text
+-----------------------------------------------------------------------------+
|                        Python Public API (`phala`)                          |
|  phala.env | phala.dp | phala.policies | phala.agents | phala.features      |
|  phala.training | phala.evaluation | phala.visualization                    |
+-----------------------------------------------------------------------------+
|                   Zero-Copy & Batch `nanobind` Bridge (`_core`)             |
|  * Batch `.fit_*()` loops execute natively in C++20 without GIL/Python hops |
|  * `nb::ndarray` zero-copy read-only views into C++ `std::vector` memory    |
+-----------------------------------------------------------------------------+
|                 Standalone C++20 Computational Core (`libphala_core`)       |
|  * `core/` (types, step flags, version)   * `random/` (deterministic Rng)   |
|  * `env/` (Discrete/Box spaces, TabularMDP, classic & continuous envs)      |
|  * `dp/` (Policy Evaluation, Policy Iteration, Value Iteration)             |
|  * `policies/` (Random, Greedy, EpsilonGreedy, Softmax + schedules)         |
|  * `features/` (TileCoding, RBFFeatures)                                    |
|  * `agents/` (MC, Off-Policy MC, TD, n-Step, Traces, Planning, Linear FA)   |
+-----------------------------------------------------------------------------+
```

---

## 2. Core Architectural Contracts

### 2.1 MDP vs. Environment Separation

* **`TabularMDP` (`phala.env.TabularMDP`)** represents the pure mathematical specification $(S, A, P, R, \gamma, \mu_0, \mathcal{T})$ and validates transition row-stochasticity ($\sum_{s'} P(s, a, s') = 1$). Dynamic Programming solvers (`PolicyEvaluation`, `PolicyIteration`, `ValueIteration`) operate exclusively on `TabularMDP`.
* **`Environment` (`phala.env.Environment`)** represents an interactive world exposing `reset(seed=...) -> (obs, info)` and `step(action) -> StepResult(observation, reward, terminated, truncated, info)`. Model-free agents interact strictly through this contract.

### 2.2 `terminated` vs. `truncated` Bootstrapping Semantics

* **`terminated = True`**: True absorbing terminal state reached; bootstrap value is strictly $0$.
* **`truncated = True`**: Episode interrupted by an external horizon (`max_steps`); agents bootstrap from $V(s_{t+1})$ or $Q(s_{t+1}, a_{t+1})$ while resetting episode eligibility traces cleanly at episode boundaries.

### 2.3 Agent vs. Policy Separation

* **Standalone Policies (`phala.policies`)**: `RandomPolicy`, `GreedyPolicy`, `EpsilonGreedyPolicy`, and `SoftmaxPolicy` implement `select_action(q_values)`, `action_probs(q_values)`, and `on_episode_end()` with independent `Rng` streams.
* **Learning Agents (`phala.agents`)**: Tabular (`MonteCarloControl`, `OffPolicyMonteCarloControl`, `SARSA`, `ExpectedSARSA`, `QLearning`, `DoubleQLearning`, `NStepSARSA`, `SARSALambda`, `WatkinsQLambda`), planning (`DynaQ`, `PrioritizedSweeping`), and linear function approximation (`SemiGradientSarsaLambda`) agents accept any `BasePolicy` or fall back to an internal `EpsilonGreedyPolicy`.

### 2.4 Memory Ownership & Checkpoint Serialization

* **C++20 RAII Ownership**: All Q-tables, visit counts, learned transition models, weight matrices $W \in \mathbb{R}^{A \times D}$, and eligibility traces $Z \in \mathbb{R}^{A \times D}$ live inside C++ `std::vector` buffers.
* **Zero-Copy Python Views**: Properties such as `agent.q_table`, `agent.weights`, and `agent.eligibility_traces` return read-only `numpy.ndarray` views (`nb::rv_policy::reference_internal`) pointing directly at C++ memory with zero heap duplication.
* **Checkpoint Restoration (`save_checkpoint` / `load_checkpoint`)**: Parameters are serialized to `.npz` + `manifest.json` and restored directly into the backing C++20 buffers via validated `ctypes.memmove` writes after shape/dimension checks.

### 2.5 White-Box Explainability & 3-Layer Visualization

* Every agent and DP solution exposes `.explain(state)` returning structured action Q-values, advantages $A(s, a) = Q(s, a) - V(s)$, policy probabilities, policy entropy, visit/uncertainty or active-feature diagnostics, and a human-readable summary.
* **`phala.visualization`** provides three decoupled rendering tiers:
  1. **Terminal Unicode (`format_policy_grid`, `format_value_grid`)**: Zero external dependencies.
  2. **Static Publication Plots (`plot_learning_curves`)**: Headless Matplotlib (`Agg`) with rolling means and $\pm 1\sigma$ confidence bands.
  3. **Interactive Heatmaps (`plot_value_heatmap`, `plot_gridworld_policy`)**: Standalone self-contained Plotly HTML with per-state diagnostic hover tooltips.