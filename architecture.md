# Phala — Architecture Specification

**Version:** 1.1
**Status:** Initial Architecture  
**Project:** Phala Reinforcement Learning Library  
**Core Language:** C++20  
**Primary Interface:** Python  
**Numerical Backend:** NumPy  
**Bindings:** nanobind  
**Build System:** CMake  
**License:** GNU GPL-3.0-or-later

---

# 1. Introduction

## 1.1 Overview

Phala is a from-scratch Reinforcement Learning (RL) library combining Python's flexibility with the computational capabilities of C++20.

The project aims to provide a modular, extensible, mathematically transparent, and performance-conscious framework for implementing and experimenting with Reinforcement Learning algorithms.

Unlike frameworks that primarily provide abstractions over existing implementations, Phala aims to implement its own foundational components, environments, algorithms, and computational infrastructure.

Phala follows a hybrid architecture:

- Python provides the primary user interface and algorithm implementations.
    
- C++20 provides selected computationally intensive components.
    
- NumPy provides numerical array operations.
    
- nanobind connects the C++ backend to Python.
    

The project will initially focus exclusively on Classical Reinforcement Learning.

Deep Reinforcement Learning will be introduced as a separate development stage after the Classical RL foundation is mature.

## 1.2 Architectural Goals

The architecture must satisfy the following goals:

1. **Modularity:** Components should have clearly defined responsibilities.
    
2. **Mathematical transparency:** Algorithms should be readable and traceable to their mathematical formulations.
    
3. **Performance:** Computational bottlenecks should be eligible for C++ acceleration.
    
4. **Extensibility:** New algorithms, environments, and policies should be straightforward to introduce.
    
5. **Reproducibility:** Experiments must support controlled random seeds.
    
6. **Testability:** Components must be independently testable.
    
7. **Language separation:** The C++ core must not depend on Python.
    
8. **Minimal dependencies:** Dependencies should be introduced only when justified.
    
9. **Future compatibility:** The architecture should not prevent a future Deep RL extension.
    

## 1.3 Non-Goals

The initial architecture does not aim to:

- Implement Deep RL immediately.
    
- Replace NumPy with a custom numerical engine.
    
- Reimplement every Python operation in C++.
    
- Depend on Gymnasium for native environments.
    
- Introduce a custom tensor or automatic differentiation system.
    
- Optimize code before identifying measurable bottlenecks.
    
- Support distributed RL training in the initial release.
    

---

# 2. Technology Stack

|Component|Technology|
|---|---|
|Core implementation|C++20|
|Algorithms|Python|
|Numerical operations|NumPy|
|Python bindings|nanobind|
|Build configuration|CMake|
|Python packaging|scikit-build-core|
|C++ testing|GoogleTest|
|Python testing|pytest|
|Benchmarking|Google Benchmark|
|Visualization|Matplotlib (optional)|
|License|GPL-3.0-or-later|

## 2.1 Technology Principles

The technology stack is intentionally small.

Each dependency must provide a meaningful capability that justifies its inclusion.

C++ dependencies must remain compatible with the project's licensing requirements.

Python dependencies must not unnecessarily restrict the library's installation or usage.

---

# 3. High-Level System Architecture

Phala consists of three major layers.

1. Python API and Reinforcement Learning layer.
    
2. C++ computational backend.
    
3. Binding and integration layer.
    

```
                  USER APPLICATION
                         |
                         v
              +---------------------+
              |    Python API       |
              |                     |
              | Trainer             |
              | Evaluation          |
              | Experiment Manager  |
              +---------------------+
                         |
                         v
              +---------------------+
              |  Reinforcement      |
              |  Learning Layer     |
              |                     |
              | Algorithms          |
              | Agents              |
              | Policies            |
              | Environments        |
              +---------------------+
                         |
             +-----------+-----------+
             |                       |
             v                       v
     +---------------+       +---------------+
     |    NumPy      |       | nanobind       |
     |               |       | Integration    |
     | Numerical     |       +---------------+
     | Operations    |               |
     +---------------+               v
                             +------------------+
                             | C++20 Backend    |
                             |                  |
                             | Core Primitives  |
                             | RNG              |
                             | Sampling         |
                             | Transition Kernels|
                             | Optimized Math   |
                             +------------------+
```

This is a logical architecture, not a requirement that every Python operation cross into C++.

Only components with a justified performance benefit should use the backend.

---

# 4. Python Layer

Python is the primary development and experimentation layer.

It owns the high-level Reinforcement Learning abstractions and algorithm implementations.

## 4.1 Core Responsibilities

The Python layer contains:

- Public API.
    
- Reinforcement Learning algorithms.
    
- Policies.
    
- Agents.
    
- Training orchestration.
    
- Evaluation.
    
- Experiment configuration.
    
- Logging.
    
- Visualization.
    
- Environment interfaces.
    
- High-level numerical logic.
    

## 4.2 Algorithms

Algorithms are implemented in Python first.

This provides:

- Readability.
    
- Easier mathematical verification.
    
- Faster development.
    
- Easier experimentation.
    
- Straightforward debugging.
    

The Python implementation should serve as the reference implementation when an equivalent C++ acceleration is introduced.

Algorithms should not directly depend on implementation details of the C++ backend.

## 4.3 Agents

An agent represents the learning entity interacting with an environment.

Its responsibilities may include:

- Selecting actions.
    
- Maintaining learning state.
    
- Updating internal knowledge.
    
- Interacting with policies.
    
- Receiving transitions.
    
- Coordinating algorithm execution.
    

Agents should remain separate from environments and policies.

## 4.4 Policies

A policy determines action-selection behavior.

Initial policy implementations:

- RandomPolicy
    
- GreedyPolicy
    
- EpsilonGreedyPolicy
    
- SoftmaxPolicy
    

Policies should expose clear interfaces and support reproducible randomness.

## 4.5 Training

The training layer coordinates interaction between agents and environments.

Responsibilities include:

- Episode execution.
    
- Step tracking.
    
- Reward collection.
    
- Termination handling.
    
- Truncation handling.
    
- Training callbacks where justified.
    
- Experiment results.
    

Training orchestration should not contain algorithm-specific update equations.

---

# 5. C++ Computational Backend

The C++ backend uses C++20.

It exists to accelerate selected computationally intensive components without compromising the readability of Python implementations.

## 5.1 Responsibilities

Potential backend responsibilities include:

- Core computational primitives.
    
- Random-number generation.
    
- Sampling operations.
    
- Environment transition kernels.
    
- Selected tabular numerical operations.
    
- Future performance-critical utilities.
    

The exact boundary should be determined through profiling and benchmarking.

## 5.2 Independence

The C++ core must compile independently of Python and nanobind.

The core must not:

- Include Python headers.
    
- Depend on Python runtime objects.
    
- Require NumPy.
    
- Require nanobind.
    
- Contain Python-specific ownership semantics.
    

The binding layer is responsible for exposing selected functionality.

## 5.3 Design Principles

C++ implementation should prioritize:

- RAII.
    
- Clear ownership.
    
- Const correctness.
    
- Well-defined interfaces.
    
- Minimal unnecessary allocation.
    
- Testability.
    
- Predictable behavior.
    
- Appropriate exception handling.
    

Avoid premature abstractions and unnecessary templates.

---

# 6. Binding Layer

nanobind connects selected C++ functionality to Python.

It is an integration boundary, not a place for Reinforcement Learning algorithms.

## 6.1 Responsibilities

The binding layer handles:

- Exposing C++ types and functions.
    
- Translating data between Python and C++.
    
- Managing object lifetimes.
    
- Handling exceptions.
    
- Exposing optimized operations.
    

## 6.2 Performance Considerations

Python/C++ transitions introduce overhead.

Therefore:

- Prefer coarse-grained operations.
    
- Avoid excessive individual function calls.
    
- Prefer batch processing where appropriate.
    
- Minimize unnecessary memory copies.
    
- Release the Python GIL around sufficiently long C++ operations when safe.
    

## 6.3 Ownership and Memory

Every exposed object must have clearly defined ownership and lifetime rules.

Do not expose references to temporary or invalidated objects.

The binding layer must preserve the lifetime guarantees of the underlying C++ implementation.

---

# 7. Numerical Architecture

NumPy is the initial numerical backend.

It will support:

- Numerical arrays.
    
- Vector operations.
    
- Matrix operations.
    
- Probability calculations.
    
- Value-function representations.
    
- Tabular RL computations.
    

The project will not introduce a custom tensor system during Classical RL.

C++ acceleration must be justified by actual measurements.

Python and C++ implementations must be compared using equivalent inputs and workloads.

---

# 8. Reinforcement Learning Domain Architecture

Phala must preserve clear boundaries between mathematical models, environments, agents, policies, and algorithms.

## 8.1 Markov Decision Processes

An MDP represents the mathematical formulation of a Reinforcement Learning problem.

It describes:

- State space.
    
- Action space.
    
- Transition probabilities.
    
- Reward function.
    
- Discount factor.
    

An MDP model may provide transition and reward information to model-based algorithms.

It must not be confused with the environment interaction interface.

## 8.2 Environments

An environment implements the interaction interface between an agent and a world.

Conceptual interface:

```
observation, info = env.reset(seed=42)

observation, reward, terminated, truncated, info = (
    env.step(action)
)
```

The interface must distinguish:

- Termination: The environment reached a terminal condition.
    
- Truncation: The episode stopped for an external reason.
    

This distinction is necessary for correct learning updates.

Environments should support reproducible seeding.

## 8.3 State and Observation

State and observation must remain conceptually distinct.

A fully observable environment may expose the state directly.

A partially observable environment may expose only an observation.

This distinction preserves future extensibility.

## 8.4 Spaces

Initial abstractions:

- Discrete
    
- Box
    

Discrete represents finite sets of possible values.

Box represents bounded numerical spaces.

Initial implementation should prioritize the requirements of Classical RL.

## 8.5 Model-Based and Model-Free Learning

Model-based algorithms can use explicit transition and reward models.

Examples include:

- Policy Iteration.
    
- Value Iteration.
    
- Dyna-Q.
    

Model-free algorithms learn from experience without requiring a known transition model.

Examples include:

- Monte Carlo Control.
    
- SARSA.
    
- Q-Learning.
    

The architecture must support both approaches without forcing every environment to expose a complete MDP model.

---

# 9. Environment Architecture

Phala will implement native environments.

Gymnasium is not a foundational dependency.

Initial environments:

1. Multi-Armed Bandit.
    
2. GridWorld.
    

Potential later environments:

- Random Walk.
    
- Frozen Lake.
    
- Cliff Walking.
    
- Blackjack.
    
- CartPole.
    

Environment interfaces should remain consistent.

Environment dynamics should be independently testable.

Randomized behavior must support reproducible seeds.

---

# 10. Classical RL Algorithm Architecture

Algorithms are organized by mathematical family.

```
algorithms/
|
+-- dynamic_programming/
|   |
|   +-- policy_evaluation
|   +-- policy_improvement
|   +-- policy_iteration
|   +-- value_iteration
|   +-- modified_policy_iteration
|
+-- monte_carlo/
|   |
|   +-- first_visit
|   +-- every_visit
|   +-- on_policy_control
|   +-- exploring_starts
|   +-- off_policy
|
+-- temporal_difference/
|   |
|   +-- td_zero
|   +-- n_step_td
|   +-- sarsa
|   +-- expected_sarsa
|   +-- q_learning
|   +-- double_q_learning
|   +-- eligibility_traces
|
+-- planning/
    |
    +-- dyna_q
    +-- prioritized_sweeping
```

All algorithms should have:

- Clear mathematical definitions.
    
- Documented assumptions.
    
- Well-defined inputs and outputs.
    
- Unit tests.
    
- Reference examples.
    
- Reproducible demonstrations.
    

The implementation order is defined in ROADMAP.md.

---

# 11. Randomness and Reproducibility

Randomness is fundamental to Reinforcement Learning.

Phala must provide controlled random-number generation.

Requirements:

- Explicit seeding.
    
- Independent random streams where appropriate.
    
- Reproducible environment behavior.
    
- Reproducible policy sampling.
    
- Reproducible experiment configurations.
    

Python and C++ random-number generation must have clearly documented behavior.

Do not assume that identical numeric seeds automatically produce identical sequences across different RNG implementations.

---

# 12. Error Handling and Validation

Invalid configurations should fail clearly and early.

Examples include:

- Invalid transition probabilities.
    
- Invalid state indices.
    
- Invalid actions.
    
- Invalid probability distributions.
    
- Invalid learning rates.
    
- Invalid discount factors.
    
- Incompatible spaces.
    
- Incorrect environment interaction.
    

C++ should use appropriate exception types.

Python should expose meaningful, understandable errors.

Avoid silent correction of invalid mathematical inputs unless explicitly documented.

---

# 13. Testing Architecture

Testing is mandatory at every layer.

## 13.1 C++ Unit Tests

Use GoogleTest.

Test core components independently of Python.

## 13.2 Python Unit Tests

Use pytest.

Test:

- Algorithms.
    
- Policies.
    
- Agents.
    
- Spaces.
    
- Environments.
    
- Training utilities.
    

## 13.3 Mathematical Tests

Verify:

- Bellman equations.
    
- Returns.
    
- Value updates.
    
- Policy evaluation.
    
- Probability distributions.
    
- TD updates.
    
- Importance sampling.
    

## 13.4 Integration Tests

Validate complete agent-environment interactions.

## 13.5 Reference Tests

Compare accelerated C++ functionality against Python reference implementations.

## 13.6 Statistical Tests

Evaluate stochastic algorithms across multiple seeds.

Avoid relying on a single training run to establish correctness.

## 13.7 Performance Tests

Use benchmarks to measure:

- Operations per second.
    
- Episodes per second.
    
- Training time.
    
- Binding overhead.
    
- Memory consumption.
    

Performance improvements must be supported by measurements.

---

# 14. Build and Packaging Architecture

CMake manages the C++ build.

scikit-build-core manages Python packaging and integrates the CMake build with Python installation.

nanobind builds the Python extension.

The architecture must support:

1. Independent C++ compilation.
    
2. Python extension compilation.
    
3. Python package installation.
    
4. Importing the installed package.
    
5. Running C++ and Python tests.
    

The initial build must be minimal and reproducible.

---

# 15. Proposed Source Organization

```
phala/
|
+-- CMakeLists.txt
+-- pyproject.toml
+-- LICENSE
+-- NOTICE
+-- README.md
+-- ARCHITECTURE.md
+-- ROADMAP.md
+-- CONTRIBUTING.md
+-- CHANGELOG.md
|
+-- cpp/
|   |
|   +-- include/phala/
|   |   +-- core/
|   |   +-- spaces/
|   |   +-- environments/
|   |   +-- random/
|   |   +-- math/
|   |   +-- utils/
|   |
|   +-- src/
|   |   +-- core/
|   |   +-- environments/
|   |   +-- random/
|   |   +-- bindings/
|   |
|   +-- tests/
|
+-- python/
|   |
|   +-- phala/
|       +-- core/
|       +-- spaces/
|       +-- environments/
|       +-- policies/
|       +-- agents/
|       +-- algorithms/
|       +-- training/
|       +-- evaluation/
|       +-- utils/
|
+-- tests/
|   +-- python/
|   +-- integration/
|   +-- reference/
|
+-- benchmarks/
+-- examples/
+-- docs/
```

This structure is a starting proposal.

Directories and abstractions should be introduced when needed rather than created as empty placeholders.

---

# 16. Future Deep RL Compatibility

Deep RL is outside the scope of the initial implementation.

The architecture should nevertheless avoid decisions that unnecessarily prevent future extensions.

Potential future requirements:

- Function approximation.
    
- Neural network integration.
    
- Tensor operations.
    
- Automatic differentiation.
    
- Experience replay.
    
- Vectorized environments.
    
- GPU acceleration.
    
- Deep Q-Networks.
    
- Policy Gradients.
    
- Actor-Critic.
    
- PPO.
    

The exact architecture for these components will be decided after Classical RL is mature.

Do not prematurely implement Deep RL infrastructure.

---

# 17. Performance Philosophy

Performance is important, but correctness comes first.

Phala must follow a measurement-driven approach.

1. Implement a readable Python reference.
    
2. Establish correctness through tests.
    
3. Benchmark representative workloads.
    
4. Identify genuine bottlenecks.
    
5. Implement C++ acceleration where justified.
    
6. Compare performance against the Python baseline.
    
7. Preserve correctness and reproducibility.
    

Do not optimize code merely because it is written in Python.

Do not assume C++ acceleration is automatically faster after binding overhead.

---

# 18. Architectural Constraints

The following decisions are fixed unless explicitly reviewed and approved by the project owner:

1. C++20 is the core language standard.
    
2. Python is the primary algorithm implementation language.
    
3. NumPy is the initial numerical backend.
    
4. nanobind is the Python binding framework.
    
5. CMake is the build system.
    
6. scikit-build-core handles Python packaging.
    
7. The initial environment strategy is native.
    
8. Classical RL precedes Deep RL.
    
9. The C++ core must compile independently of Python.
    
10. The project uses GNU GPL-3.0-or-later.
    

Any proposed architectural change must explain:

- The problem being solved.
    
- The benefits.
    
- The trade-offs.
    
- The added complexity.
    
- The alternatives considered.
    
- Whether the change is necessary now or can wait.
    

The project owner has final authority over architectural decisions.

---

# 19. Conclusion

Phala is designed as a hybrid Reinforcement Learning library that combines Python's accessibility with C++20's computational capabilities.

Its architecture prioritizes:

- Mathematical correctness.
    
- Readable implementations.
    
- Modular design.
    
- Reproducibility.
    
- Measured performance.
    
- Minimal dependencies.
    
- Long-term extensibility.
    
- Open-source collaboration.
    

The initial goal is to establish a reliable Classical RL framework.

Deep RL will follow only after the foundational architecture and Classical RL implementation are sufficiently mature.

**Understand the mathematics. Build the machinery. Measure the performance. Share the improvements.*


# 20. Implementation Boundaries and Build Contracts

## 20.1 C++ Core Independence

The `phala_core` CMake target must compile without knowledge of:

- Python headers.
    
- NumPy headers.
    
- nanobind headers.
    
- Python runtime objects.
    

The C++ core must be independently buildable and testable.

CMake must expose:

- `PHALA_BUILD_PYTHON`
    
- `PHALA_BUILD_TESTS`
    

Standalone C++ builds must not require a Python installation.

When building through scikit-build-core, Python extension compilation should be enabled automatically unless explicitly overridden.

## 20.2 Binding Boundary

`cpp/src/bindings/` contains only the Python/C++ integration layer.

It is responsible for:

- Translating arguments.
    
- Exposing C++ functions and types.
    
- Managing Python/C++ object lifetimes.
    
- Translating exceptions.
    
- Handling NumPy buffer interoperability.
    

The extension module will be exposed as:

`phala._core`

The binding layer must not contain Reinforcement Learning algorithm implementations.

## 20.3 Python Reference Implementations

Every Classical RL algorithm must first have a Python implementation using NumPy.

Python algorithms must not depend on private C++ implementation details.

C++ acceleration is introduced only after:

1. Python implementation is correct.
    
2. Tests establish correctness.
    
3. Representative benchmarks identify a bottleneck.
    
4. The acceleration provides a measurable benefit.
    

## 20.4 NumPy and C++ Interoperability

Where appropriate, nanobind's ndarray interface may be used for NumPy interoperability.

Requirements:

- Validate dtype, shape, and strides.
    
- Handle contiguous and non-contiguous inputs explicitly.
    
- Avoid unnecessary copies.
    
- Define memory ownership and lifetime requirements.
    
- Never retain pointers to temporary or invalidated Python buffers.
    
- Release the GIL only when the operation no longer accesses Python objects or Python APIs.
    

## 20.5 MDP and Environment Separation

The MDP is a mathematical model.

The Environment is an interaction interface.

The initial finite MDP representation must support:

- Transition probabilities: P(s' | s, a).
    
- Expected reward model: R(s, a, s').
    
- Discount factor: gamma.
    

The Environment must independently support:

- reset(seed)
    
- step(action)
    
- terminated
    
- truncated
    
- info
    

An environment is not required to expose its complete transition model.

State and observation must remain distinct concepts.

## 20.6 Random Number Generator Isolation

Python and C++ own independent random-number streams.

Python initially uses NumPy's Generator interface.

C++ may use std::mt19937_64 or another explicitly selected engine.

Identical seeds do not imply identical sequences across implementations.

Each layer must document its seeding and reproducibility contract.

## 20.7 Directory Creation Discipline

Do not create empty placeholder directories.

Only introduce directories when an implementation requires them.

The initial repository structure must remain minimal and grow incrementally.

## 20.8 Exception Handling

The C++ core should use standard C++ exception types.

The binding layer should rely on nanobind's standard exception translation where applicable.

Python-facing errors must remain clear and predictable.

## 20.9 Editable Builds

scikit-build-core manages Python packaging.

Editable installation should be supported.

The editable build mode must be selected deliberately, with redirect mode preferred initially unless development requirements justify in-place builds.