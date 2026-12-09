# Phala Architecture (`v0.1.0`)

Phala is structured as a two-layer hybrid engine: a dependency-free **C++20 numerical and simulation core (`phala_core`)** compiled via CMake and `scikit-build-core`, bound into Python through **`nanobind` (`phala._core`)**, and wrapped by an ergonomic, strongly typed **Python API (`phala.*`)**.

---

## 1. Repository & Module Map

```text
Phala/
├── CMakeLists.txt                     # C++20 static core + nanobind module + GoogleTest targets
├── pyproject.toml                     # scikit-build-core packaging & pytest configuration
├── cpp/
│   ├── include/phala/
│   │   ├── core/                      # Scalar/Id typedefs, StepFlags, validation, version
│   │   ├── random/                    # Deterministic SplitMix64 + Xoshiro256** PRNG
│   │   ├── env/                       # Space, Environment, TabularMDP, classic environments
│   │   ├── dp/                        # DpSolution, StateExplanation, PE/PI/VI solvers
│   │   └── agents/                    # EpsilonSchedule, tabular TD/MC, n-step SARSA, Dyna-Q
│   ├── src/
│   │   ├── random/rng.cpp
│   │   ├── env/{tabular_mdp,classic}.cpp
│   │   ├── dp/solvers.cpp
│   │   ├── agents/{tabular_agents,planning_agents}.cpp
│   │   └── bindings/module.cpp        # nanobind _core extension & zero-copy ndarray views
│   └── tests/                         # Standalone GoogleTest suite (test_core, M1–M5)
├── python/phala/
│   ├── __init__.py                    # Unified top-level public exports & __version__
│   ├── core/                          # SeedManager, StepFlags, StepResult, validation
│   ├── env/                           # Space, Environment ABC, TabularMDP, classic envs
│   ├── dp/                            # BaseDpSolver, PolicyEvaluation, PolicyIteration, ValueIteration
│   └── agents/                        # BaseTabularAgent, TD/MC agents, NStepSARSA, DynaQ
├── tests/python/                      # pytest suite verifying C++/Python parity & explain()
├── benchmarks/
│   ├── README.md                      # Benchmark methodology & v0.1.0 reference results
│   └── run_benchmarks.py              # Reproducible latency, throughput, and sample-efficiency suite
└── examples/whitebox_walkthrough.py   # End-to-end DP, control, and Dyna-Q walkthrough
```

---

## 2. Core Design Principles

### A. Zero-Copy Memory Views Across the C++/Python Boundary
Large state-action tables (`values`, `q_values`, `q_table`, `visit_counts`, `policy`, `policy_probs`, and Dyna-Q's `learned_model` buffers) are allocated once in contiguous row-major `std::vector` storage inside C++20 objects.
* `module.cpp` exposes these buffers using `nb::ndarray<nb::numpy, const T, nb::ndim<K>>` paired with `nb::rv_policy::reference_internal`.
* Python properties (`agent.q_table`, `solver.values`, `dyna.learned_model["reward"]`) wrap those pointers directly as read-only NumPy arrays with **zero memory copies** and lifetime safety tied to the owning C++ object.

### B. Sparse Adjacency Caching in Dynamic Programming (`phala::dp`)
Dense `(S, A, S)` matrix multiplications waste $O(S^2 A)$ work on grid and graph MDPs where each `(s, a)` transitions to only $1$–$4$ successor states.
* `TabularMDP` caches sparse outgoing transition lists per `(s, a)` pair.
* `PolicyEvaluation`, `PolicyIteration`, and Gauss-Seidel `ValueIteration` iterate strictly over non-zero transitions, yielding **8.8x–104.5x speedups** over dense NumPy Bellman sweeps while preserving exact floating-point tolerances.

### C. Native C++ Rollout Loop with Pure-Python Environment Fallback (`phala::agents`)
* When `agent.fit(env)` is called on any C++-backed environment (`GridWorld`, `FrozenLake`, `CliffWalking`, `MdpEnvironment`, `MultiArmedBandit`), `BaseTabularAgent._try_fast_cpp_fit()` dispatches directly to a typed C++20 `fit_*` entry point, running the entire multi-thousand-episode simulation and update loop inside C++ at **3.3M–5.6M steps/sec**.
* When `agent.fit(env)` receives a user-defined pure-Python `Environment` subclass, `_fit_python_env()` drives `env.reset()` / `env.step()` in Python and feeds transitions into the exact same C++ update kernels (`update_step` or `update_episode`).

### D. Explicit `terminated` vs. `truncated` Bootstrapping
Following modern Gymnasium semantics, `StepFlags` distinguishes true environment termination (`terminated = True`, e.g., reaching a goal or falling into a pit/cliff) from artificial horizon cutoffs (`truncated = True`, e.g., hitting `max_steps`).
* All TD, $n$-step SARSA, and Dyna-Q targets zero out future discounted value **only** when `terminated == True`, continuing to bootstrap $\gamma^k V(s')$ when `truncated == True`.

### E. Deterministic PRNG Architecture (`phala::random::Rng`)
`phala::random::Rng` combines a **SplitMix64** seed mixer with a **Xoshiro256\*\*** generator. Both environments and agents hold independent, explicitly seedable `Rng` instances—eliminating global RNG state and guaranteeing bit-for-bit reproducible trajectories across C++ and Python.

### F. White-Box `explain(state)` Contract
Every solver and agent implements `.explain(state)` returning a structured Python dictionary:
* **DP Solvers:** `state_value`, `optimal_action`, `policy_action`, `policy_entropy`, per-action `q_value`, `advantage`, and exact stochastic transition `branches` (`next_state`, `probability`, `reward`, `next_state_value`, `discounted_return`).
* **Tabular Agents:** `state_value`, `greedy_action`, `policy_entropy`, `total_visits`, epistemic `uncertainty_score` ($1 / \sqrt{N(s) + 1}$), and per-action `q_value` (`q_value_b` for Double Q-Learning), `advantage`, `visit_count`, and `policy_prob`.
* **Dyna-Q:** Augments each action breakdown with `learned_model` (`known`, `next_state`, `reward`, `terminated`) and reports total `observed_pair_count`.