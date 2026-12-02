
# Phala — Project Blueprint

> *Build openly. Understand deeply. Embed anywhere.*

**Project:** Phala  
**Domain:** Reinforcement Learning  
**Architecture:** Hybrid Python + C++  
**C++ Standard:** C++20  
**License:** Apache-2.0  
**Development Strategy:** Classical RL first, Deep RL second

---

# 1. Project Vision

## 1.1 What is Phala?

Phala is a from-scratch Reinforcement Learning library designed to provide a transparent, extensible, educational, and performant foundation for developing and experimenting with RL algorithms.

Phala aims to combine:

- The readability and flexibility of Python.
- The performance and control of C++.
- The numerical capabilities of NumPy.
- A modular architecture that supports classical and eventually deep reinforcement learning.

Phala is not intended to be merely a wrapper around existing reinforcement learning frameworks.

Its goal is to make reinforcement learning algorithms understandable, implementable, testable, and extensible.

## 1.2 Name and Philosophy

The name Phala comes from the Sanskrit word फल, meaning fruit, result, outcome, or consequence.

This connects naturally to reinforcement learning:

- An agent takes an action.
- The environment responds.
- The agent receives a reward.
- The agent learns from the consequences of its actions.

The name represents the relationship between actions and outcomes.

## 1.3 Long-Term Vision

Phala will be developed in two major stages.

### Stage I — Classical Reinforcement Learning

Build a complete classical RL foundation, including:

- MDPs and mathematical foundations.
- Native environments.
- Policies and agents.
- Dynamic Programming.
- Monte Carlo methods.
- Temporal Difference learning.
- Planning algorithms.
- Training and evaluation infrastructure.
- Experiment tracking and visualization.

### Stage II — Deep Reinforcement Learning

After the classical foundation is stable:

- Function approximation.
- Tensor operations.
- Automatic differentiation.
- Experience replay.
- Deep Q-Networks.
- Policy gradients.
- Actor-Critic methods.
- Advanced optimization and acceleration.

**Important:** Deep RL must not be developed in parallel with the initial Classical RL implementation. The Classical RL stage must establish a reliable foundation first.

---

# 2. Finalized Technology Stack

The following decisions are finalized and must not be changed without explicit architectural justification and approval.

| Component            | Technology             |
| -------------------- | ---------------------- |
| Primary language     | Python                 |
| Systems language     | C++20                  |
| Numerical backend    | NumPy                  |
| C++/Python bindings  | nanobind               |
| Build system         | CMake                  |
| Python packaging     | scikit-build-core      |
| Environment strategy | Native implementations |
| Testing — C++        | GoogleTest             |
| Testing — Python     | pytest                 |
| License              | Apache-2.0             |

## 2.1 Language Responsibilities

### Python

Python will handle:

- RL algorithms.
- Policies.
- Agents.
- Training orchestration.
- Evaluation.
- Experiment management.
- Configuration.
- Logging.
- Visualization.
- High-level environment interfaces.
- Public API.

### C++20

C++ will handle selected performance-critical components:

- Computational primitives.
- Environment transition kernels where beneficial.
- Random number generation and sampling primitives.
- Selected tabular numerical operations.
- Performance-sensitive operations.
- Future acceleration infrastructure.

The C++ core must be independently compilable without Python or nanobind.

### NumPy

NumPy will provide:

- Numerical arrays.
- Vector and matrix operations.
- Probability distributions.
- Numerical calculations.
- Reference numerical implementations where appropriate.

Do not introduce Eigen or a custom tensor engine in Stage I without a demonstrated need.

## 2.2 Binding Strategy

nanobind will connect selected C++ functionality to Python.

Requirements:

- Keep bindings separate from core C++ implementation.
- Minimize unnecessary Python/C++ boundary crossings.
- Prefer batch operations over repeated small calls.
- Establish explicit ownership and lifetime conventions.
- Release the GIL around long-running C++ operations where safe.
- Test exception propagation and memory ownership.

---

# 3. Architectural Principles

## 3.1 Separation of Responsibilities

Phala must maintain clear separation between:

- Mathematical models.
- Environments.
- Policies.
- Agents.
- Algorithms.
- Training.
- Evaluation.
- Experiment management.

Avoid tightly coupling algorithms to individual environments.

## 3.2 MDP and Environment Separation

An MDP represents the mathematical problem.

An environment represents an interactive implementation of a world.

These concepts must not be conflated.

The MDP abstraction should represent:

- State space.
- Action space.
- Transition probabilities.
- Reward function.
- Discount factor.
- Initial-state distribution.
- Terminal states.

An environment should provide an interaction interface.

Model-based algorithms may require access to transition and reward models. Model-free algorithms should not require such access.

## 3.3 Agent and Policy Separation

A policy determines how actions are selected.

An agent represents the learning entity, including its algorithm and internal learning state.

Do not unnecessarily merge policies and learning algorithms.

## 3.4 State and Observation

Do not assume that the state and observation are always identical.

The architecture should preserve the possibility of supporting partially observable environments in the future.

## 3.5 Python Reference Implementations

Python implementations should remain readable and serve as reference implementations for accelerated C++ functionality.

Correctness comes before optimization.

## 3.6 Performance Philosophy

Follow this sequence:

1. Implement a correct reference implementation.
2. Establish tests.
3. Benchmark the implementation.
4. Profile actual workloads.
5. Identify bottlenecks.
6. Optimize selected components.
7. Compare against the reference implementation.
8. Add regression benchmarks.

Never make performance claims without measurements.

---

# 4. Repository Structure

The following is the proposed initial structure. Directories should be introduced when needed rather than creating every empty directory immediately.

```text
phala/
├── CMakeLists.txt
├── pyproject.toml
├── LICENSE
├── NOTICE
├── README.md
├── PROJECT_BLUEPRINT.md
├── ARCHITECTURE.md
├── ROADMAP.md
├── CONTRIBUTING.md
├── CHANGELOG.md
├── SECURITY.md
│
├── cpp/
│   ├── include/
│   │   └── phala/
│   │       ├── core/
│   │       ├── spaces/
│   │       ├── environments/
│   │       ├── random/
│   │       ├── math/
│   │       └── utils/
│   │
│   ├── src/
│   │   ├── core/
│   │   ├── environments/
│   │   ├── random/
│   │   └── bindings/
│   │
│   └── tests/
│
├── python/
│   └── phala/
│       ├── __init__.py
│       ├── core/
│       ├── spaces/
│       ├── environments/
│       ├── policies/
│       ├── agents/
│       ├── algorithms/
│       │   ├── dynamic_programming/
│       │   ├── monte_carlo/
│       │   ├── temporal_difference/
│       │   └── planning/
│       ├── training/
│       ├── evaluation/
│       └── utils/
│
├── tests/
│   ├── python/
│   ├── integration/
│   └── reference/
│
├── benchmarks/
├── examples/
├── docs/
│   ├── mathematics/
│   ├── algorithms/
│   ├── environments/
│   ├── api/
│   ├── tutorials/
│   └── design/
│       └── decisions/
│
└── ...
```

---

# 5. Core Concepts and Contracts

## 5.1 Environment Interface

The proposed environment API:

```python
observation, info = env.reset(seed=42)

observation, reward, terminated, truncated, info = env.step(action)
```

Definitions:

- `terminated`: The task has reached a terminal state.
- `truncated`: The episode has been interrupted by an external condition, such as a time limit.

Algorithms must handle both correctly, particularly when calculating bootstrap targets.

## 5.2 Initial Spaces

Implement:

- `Discrete`
- `Box`

Each space should support:

- Sampling.
- Membership validation.
- Shape information.
- Bounds where applicable.
- Data type information.
- Reproducible random sampling.

## 5.3 Initial Environments

### Multi-Armed Bandit

Support:

- Gaussian reward distributions.
- Bernoulli reward distributions.
- Reproducible sampling.
- Action selection.
- Reward statistics.

### GridWorld

Support:

- Configurable grid dimensions.
- Start and goal positions.
- Obstacles.
- Available actions.
- Transition dynamics.
- Reward functions.
- Terminal states.
- Stochastic transitions.
- Visualization.

Future environments may include:

- Random Walk.
- Frozen Lake.
- Cliff Walking.
- Blackjack.
- CartPole.

## 5.4 Initial Policies

- RandomPolicy
- GreedyPolicy
- EpsilonGreedyPolicy
- SoftmaxPolicy

Policies should expose action probabilities when required by algorithms such as Expected SARSA and importance sampling.

## 5.5 Algorithm Contracts

Every algorithm must document:

- Required environment capabilities.
- Required policy capabilities.
- Inputs and outputs.
- Update equations.
- Hyperparameters.
- Convergence assumptions.
- Limitations.
- Termination and truncation behavior.

## 5.6 Randomness Architecture

Randomness must be reproducible and independently controllable.

Plan for:

- Master seed.
- Environment RNG.
- Agent RNG.
- Policy RNG.
- Future replay-buffer RNG.

Independent random streams should prevent unrelated components from unintentionally affecting one another's random sequences.

## 5.7 Numerical Stability

Pay attention to:

- Floating-point precision.
- Probability normalization.
- Numerical overflow and underflow.
- Convergence tolerances.
- Division by zero.
- Stable update equations.
- Statistical variation across random seeds.

---

# 6. Classical RL Algorithm Roadmap

## 6.1 Mathematical Foundations

Understand and implement:

- Markov Decision Processes.
- States and actions.
- Rewards and transition dynamics.
- Policies.
- Returns.
- Discount factors.
- State-value functions.
- Action-value functions.
- Bellman expectation equations.
- Bellman optimality equations.

## 6.2 Dynamic Programming

Implementation order:

1. Iterative Policy Evaluation.
2. Policy Improvement.
3. Policy Iteration.
4. Value Iteration.
5. Modified Policy Iteration.

## 6.3 Monte Carlo Methods

Implementation order:

1. First-Visit Monte Carlo Prediction.
2. Every-Visit Monte Carlo Prediction.
3. On-Policy Monte Carlo Control.
4. Exploring Starts.
5. Epsilon-Soft Policies.
6. Off-Policy Monte Carlo.
7. Ordinary Importance Sampling.
8. Weighted Importance Sampling.

## 6.4 Temporal Difference Learning

Implementation order:

1. TD(0).
2. n-Step TD.
3. SARSA.
4. Expected SARSA.
5. Q-Learning.
6. Double Q-Learning.
7. Eligibility Traces.
8. TD(lambda).
9. SARSA(lambda).

## 6.5 Planning

Implementation order:

1. Dyna-Q.
2. Prioritized Sweeping.

---

# 7. Training and Experimentation Infrastructure

## 7.1 Agent Architecture

Establish a flexible agent interface supporting:

- Action selection.
- Experience collection.
- Learning and updates.
- Internal learning state.
- Policy access.
- Reproducible initialization.

Avoid unnecessarily rigid inheritance hierarchies.

## 7.2 Trainer

The trainer should support:

- Episode execution.
- Training loops.
- Reward tracking.
- Episode limits.
- Callbacks.
- Logging.
- Checkpoint hooks.
- Stopping criteria.

## 7.3 Evaluation

Support:

- Evaluation episodes.
- Deterministic evaluation options.
- Mean episode reward.
- Reward variance.
- Episode length.
- Success rate.
- Multi-seed comparisons.

## 7.4 Experiment Management

Support:

- Configuration management.
- Random seed tracking.
- Hyperparameter tracking.
- Environment configuration.
- Training history.
- Metrics.
- Checkpoints.
- Metadata.
- Export.

## 7.5 Visualization

Use Matplotlib as an optional dependency.

Visualizations may include:

- Reward curves.
- Moving average rewards.
- Episode lengths.
- State-value functions.
- Action-value functions.
- GridWorld policies.
- Action distributions.
- Experiment comparisons.

---

# 8. Complete Development Roadmap

## PART I — PROJECT FOUNDATION

### M0 — Repository and Build Infrastructure

Tasks:

- Create the GitHub repository.
- Establish the directory structure.
- Configure CMake for C++20.
- Integrate nanobind.
- Configure scikit-build-core.
- Create the Python package skeleton.
- Add the Apache-2.0 license.
- Create initial documentation.
- Configure GoogleTest and pytest.
- Establish CI.
- Configure formatting and linting.

Exit criteria:

- A clean clone can build the C++ core.
- Python package can be installed.
- Python can import Phala.
- Python can call a minimal C++ function.
- C++ core builds independently of Python.

### M1 — Core Types and Computational Foundations

Tasks:

- Define core types.
- Define state, action, reward, and transition representations.
- Establish termination and truncation semantics.
- Implement error handling and validation.
- Establish C++ ownership conventions.
- Implement RNG infrastructure.
- Implement corresponding Python interfaces.
- Establish type annotations.
- Test Python/C++ interoperability.

Exit criteria:

- Core types work independently.
- Python and C++ representations interoperate correctly.
- Reproducibility and ownership tests pass.

### M2 — Spaces

Tasks:

- Implement Discrete.
- Implement Box.
- Implement sampling.
- Implement membership checks.
- Implement shape and bounds.
- Implement seeding.
- Implement data type handling.

Exit criteria:

- Spaces can represent, sample, and validate supported observations and actions.

### M3 — MDP and Mathematical Foundations

Tasks:

- Define finite MDP.
- Represent state and action spaces.
- Represent transition probabilities.
- Represent reward functions.
- Represent discount factors.
- Represent initial-state distributions.
- Represent terminal states.
- Implement validation and model queries.
- Document the Markov property.
- Document returns and value functions.
- Document Bellman equations.

Exit criteria:

- Finite MDPs can be constructed, validated, and queried.

---

## PART II — ENVIRONMENT FRAMEWORK

### M4 — Environment Interface

Tasks:

- Define reset and step.
- Define observation and action spaces.
- Establish episode lifecycle.
- Implement seeding.
- Implement terminated and truncated semantics.
- Add metadata and validation.

Exit criteria:

- A custom environment can operate through the common interface.

### M5 — Native Environments

Tasks:

- Implement Multi-Armed Bandit.
- Implement Gaussian and Bernoulli reward distributions.
- Implement GridWorld.
- Add configurable transitions and rewards.
- Add stochastic transitions.
- Add examples and visualization.

Exit criteria:

- Environments support reproducible, complete episodes.

### M6 — Environment Testing

Tasks:

- Test valid and invalid actions.
- Test boundaries.
- Test terminal states.
- Test truncation.
- Test resets.
- Test seeds.
- Test transition probabilities.
- Test rewards.
- Test long-running episodes.

Exit criteria:

- Environment dynamics are validated and documented.

---

## PART III — CLASSICAL REINFORCEMENT LEARNING

### M7 — Policies

Tasks:

- Implement RandomPolicy.
- Implement GreedyPolicy.
- Implement EpsilonGreedyPolicy.
- Implement SoftmaxPolicy.
- Define action selection.
- Define action probability interfaces.
- Test exploration and exploitation.
- Test reproducibility.

Exit criteria:

- Policies can be independently used and tested.

### M8 — Dynamic Programming

Tasks:

- Implement Iterative Policy Evaluation.
- Implement Policy Improvement.
- Implement Policy Iteration.
- Implement Value Iteration.
- Implement Modified Policy Iteration.
- Add convergence tolerances.
- Validate mathematical correctness.

Exit criteria:

- Algorithms produce correct solutions for known finite MDPs.

### M9 — Monte Carlo Methods

Tasks:

- First-Visit prediction.
- Every-Visit prediction.
- Return calculation.
- Incremental mean updates.
- On-Policy control.
- Exploring Starts.
- Epsilon-Soft policies.
- Ordinary importance sampling.
- Weighted importance sampling.
- Off-Policy prediction and control.

Exit criteria:

- Monte Carlo implementations pass mathematical and statistical tests.

### M10 — Temporal Difference Learning

Tasks:

- TD(0).
- n-Step TD.
- SARSA.
- Expected SARSA.
- Q-Learning.
- Double Q-Learning.
- Eligibility Traces.
- TD(lambda).
- SARSA(lambda).
- Validate terminal and truncation behavior.
- Compare learning curves across multiple seeds.

Exit criteria:

- TD algorithms pass correctness, reproducibility, and integration tests.

### M11 — Planning Algorithms

Tasks:

- Implement Dyna-Q.
- Implement learned environment models.
- Separate real and simulated updates.
- Implement planning steps.
- Implement Prioritized Sweeping.
- Implement predecessor tracking.
- Implement priority queues.

Exit criteria:

- Planning algorithms are validated against suitable environments.

---

## PART IV — TRAINING AND EXPERIMENTATION

### M12 — Agent Architecture

Tasks:

- Define agent interfaces.
- Implement action selection.
- Implement experience handling.
- Implement learning updates.
- Separate agent state from environment state.
- Support policy replacement.
- Support reproducible initialization.

Exit criteria:

- Agents can interact with environments through stable interfaces.

### M13 — Trainer

Tasks:

- Implement episode execution.
- Implement training loops.
- Track rewards.
- Support episode limits.
- Add callbacks.
- Add logging.
- Add checkpoint hooks.
- Add stopping criteria.

Exit criteria:

- Agents can be trained through a reusable trainer.

### M14 — Evaluation

Tasks:

- Implement evaluation episodes.
- Support deterministic evaluation.
- Calculate mean reward.
- Calculate variance.
- Track episode length.
- Calculate success rate.
- Support multi-seed evaluation.

Exit criteria:

- Training and evaluation are clearly separated.

### M15 — Experiment Management

Tasks:

- Configuration management.
- Seed tracking.
- Hyperparameter tracking.
- Environment configuration.
- Training history.
- Metrics.
- Checkpoints.
- Metadata.
- Export.

Exit criteria:

- Experiments can be reproduced and compared.

### M16 — Visualization

Tasks:

- Reward curves.
- Moving averages.
- Episode lengths.
- State-value visualization.
- Q-value visualization.
- GridWorld policy visualization.
- Action distributions.
- Experiment comparisons.

Exit criteria:

- Training and evaluation results can be meaningfully visualized.

---

## PART V — PERFORMANCE AND CLASSICAL RL RELEASE

### M17 — C++ Acceleration Audit

Tasks:

- Establish Python performance baselines.
- Profile actual workloads.
- Identify bottlenecks.
- Select appropriate C++ acceleration targets.
- Implement selected kernels.
- Design batch-oriented bindings.
- Measure boundary overhead.
- Compare Python and C++ implementations.

Exit criteria:

- Every optimization has a measurable benefit and correctness validation.

### M18 — Reliability and Hardening

Tasks:

- Enable AddressSanitizer.
- Enable UndefinedBehaviorSanitizer.
- Test memory ownership and lifetimes.
- Test exception propagation.
- Add validation tests.
- Run long-duration tests.
- Test larger state spaces.
- Review serialization.
- Review thread-safety assumptions.

Exit criteria:

- No unresolved critical correctness or memory-safety defects.

### M19 — Documentation and API Stabilization

Tasks:

- Document installation.
- Document architecture.
- Document mathematical foundations.
- Document algorithms.
- Document environments.
- Document public APIs.
- Create tutorials.
- Create examples.
- Add troubleshooting guidance.
- Establish versioning and deprecation policies.

Exit criteria:

- A new user can install Phala, run an example, and implement a custom environment.

### M20 — Classical RL Release

Tasks:

- Verify algorithm completeness.
- Verify environment completeness.
- Run all tests.
- Verify documentation.
- Verify benchmarks.
- Audit GPL compliance.
- Audit dependency licenses.
- Test clean installation.
- Build supported distributions and wheels.
- Prepare release notes.
- Publish the release.

Exit criteria:

- Phala is a documented, tested, installable, reproducible Classical RL framework.

---

## PART VI — DEEP REINFORCEMENT LEARNING

**This stage begins only after the Classical RL release.**

### M21 — Deep RL Architecture Research

Investigate:

- Tensor representations.
- Memory management.
- Numerical backends.
- Automatic differentiation.
- Gradient computation.
- Optimizers.
- CPU and GPU execution.
- Serialization.

Decide whether to use an existing mature framework or build custom tensor infrastructure.

Exit criteria:

- A documented architecture decision is approved.

### M22 — Function Approximation

Tasks:

- Define function approximation interfaces.
- Support prediction and gradient operations.
- Manage parameters.
- Integrate optimizers.
- Support persistence.

Exit criteria:

- Function approximators can be integrated with RL algorithms.

### M23 — Experience Replay

Tasks:

- Define experience representations.
- Implement circular replay buffers.
- Implement batch sampling.
- Implement prioritized replay.
- Manage memory usage.
- Support serialization.

Exit criteria:

- Replay buffers are tested and reproducible.

### M24 — Deep Q-Networks

Tasks:

- Implement DQN.
- Implement target networks.
- Integrate replay buffers.
- Implement Double DQN.
- Implement Dueling DQN.
- Optionally integrate prioritized experience replay.

Exit criteria:

- DQN implementations train and evaluate correctly on suitable environments.

### M25 — Policy Gradient Methods

Tasks:

- Implement REINFORCE.
- Implement baselines.
- Implement advantage estimation.
- Implement policy distributions.
- Implement gradient updates.

Exit criteria:

- Policy-gradient implementations pass mathematical and experimental validation.

### M26 — Actor-Critic Methods

Tasks:

- Implement Actor-Critic foundations.
- Implement A2C.
- Implement Generalized Advantage Estimation.
- Implement PPO.
- Extend with additional methods where justified.

Exit criteria:

- Actor-Critic methods are validated through reproducible experiments.

### M27 — Deep RL Optimization and Release

Tasks:

- Profile tensor operations.
- Profile memory usage.
- Optimize data movement.
- Evaluate CPU/GPU execution.
- Benchmark implementations.
- Test serialization.
- Finalize documentation.
- Prepare release.

Exit criteria:

- Deep RL functionality is documented, tested, benchmarked, and released.

---

# 9. Testing and Quality Standards

## 9.1 Testing Strategy

Use:

- GoogleTest for C++.
- pytest for Python.
- Unit tests.
- Integration tests.
- Mathematical reference tests.
- Statistical tests.
- Reproducibility tests.
- Property-based tests where useful.
- Differential tests between Python and C++ implementations.

## 9.2 Mathematical Validation

Algorithm implementations must be checked against:

- Known mathematical results.
- Small hand-verifiable MDPs.
- Reference implementations.
- Expected convergence behavior.
- Appropriate statistical properties.

## 9.3 CI

Establish CI for:

- C++ compilation.
- Python tests.
- C++ tests.
- Package installation.
- Formatting and linting.
- Sanitizers where supported.

Begin with Linux and Windows. Add macOS when justified.

## 9.4 C++ Engineering Standards

Follow:

- RAII.
- Const correctness.
- Clear ownership.
- Explicit lifetime conventions.
- Safe resource management.
- Appropriate exception handling.
- Sanitizer-backed testing.

## 9.5 Python Engineering Standards

Follow:

- Type annotations.
- Clear public/private API boundaries.
- Readable implementations.
- Meaningful docstrings.
- Consistent formatting.
- Modular design.

---

# 10. Performance and Benchmarking Standards

Performance improvements must be evidence-based.

Benchmark:

- Environment stepping.
- Random sampling.
- Tabular updates.
- Policy action selection.
- Training throughput.
- Python/C++ boundary overhead.
- Memory usage.

Benchmarking must document:

- Hardware.
- Operating system.
- Compiler and version.
- Build configuration.
- Python version.
- NumPy version.
- Workload.
- Number of runs.
- Statistical summary.

Avoid comparing implementations under unfair or inconsistent conditions.

---

# 11. Licensing and Open-Source Philosophy

## 11.1 Selected License

**Apache License 2.0**

SPDX identifier:

`Apache-2.0`

Official license:

https://www.apache.org/licenses/LICENSE-2.0

## 11.2 Licensing Motivation

Phala is designed for broad adoption across research, education, and industry.

Using Apache-2.0 allows anyone to freely use, modify, and embed Phala in both open-source and proprietary applications—just like NumPy and PyTorch—while encouraging open community contributions and providing an explicit patent grant from contributors to users.

## 11.3 Licensing Requirements

- Main project: Apache-2.0.
- C++ core: Apache-2.0.
- Python package: Apache-2.0.
- Bindings: Apache-2.0.
- Documentation licensing: decide separately.
- Third-party dependencies retain their original licenses.
- Preserve required copyright, license, and `NOTICE` attributions when redistributing.
- Audit dependency compatibility before distribution.
- Include the complete Apache-2.0 license text in `LICENSE`.

Commercial use, modification, distribution, and proprietary embedding are permitted under Apache-2.0, subject to its attribution and notice conditions.

Seek appropriate legal review for complex distribution and dependency questions.

---

# 12. Architecture Decision Records

Use Architecture Decision Records (ADRs) to document important decisions.

Suggested location:

```text
docs/design/decisions/
```

Each ADR should contain:

- Title.
- Status.
- Context.
- Decision.
- Alternatives considered.
- Consequences.
- Date.

Potential ADRs:

- Why Python algorithms and C++ acceleration?
- Why C++20?
- Why nanobind?
- Why NumPy?
- Why native environments?
- Why Apache-2.0?
- Randomness architecture.
- C++/Python ownership and memory boundary.
- Public API stability.
- Deep RL backend strategy.

Do not silently change finalized decisions.

---

# 13. Additional Engineering Considerations

These concerns must be addressed as the relevant milestones approach.

## 13.1 ABI and API Stability

- Define the C++ public API boundary.
- Keep implementation details private where appropriate.
- Establish a Python public/private API policy.
- Document compatibility expectations.
- Avoid premature ABI stability promises.

## 13.2 Environment Capabilities

Clearly distinguish:

- Environments exposing transition and reward models.
- Environments exposing interaction only.

Do not require every environment to expose a complete MDP model.

## 13.3 Termination and Bootstrapping

Explicitly document how each algorithm handles:

- Terminal states.
- Truncated episodes.
- Time limits.
- Bootstrap targets.

## 13.4 Memory and Binding Safety

Document:

- C++ ownership.
- Python object lifetime.
- Copies versus shared memory.
- GIL handling.
- Exception propagation.
- Thread-safety assumptions.

## 13.5 Supply Chain and Security

- Audit dependencies.
- Track dependency licenses.
- Review packaging security.
- Establish a vulnerability reporting process.
- Add SECURITY.md.

## 13.6 Packaging

Plan for:

- Source distributions.
- Linux wheels.
- Windows wheels.
- macOS wheels when justified.
- Reproducible clean installations.

---

# 14. Definition of Done

A milestone is complete only when:

1. Implementation is finished.
2. Relevant tests are written and passing.
3. Edge cases are considered.
4. Mathematical correctness is validated where applicable.
5. Reproducibility is verified where applicable.
6. Documentation is updated.
7. Examples are provided where appropriate.
8. Performance claims are benchmark-backed.
9. CI passes.
10. No critical unresolved defects remain.

A feature is not complete merely because its code compiles.

---

# 15. Development Rules for AI Collaborators

Any AI assistant or collaborator working on Phala must follow these rules.

## 15.1 Preserve Decisions

Do not silently change:

- C++20.
- Python-native algorithms.
- NumPy numerical backend.
- nanobind.
- CMake.
- scikit-build-core.
- Native environments.
- Classical RL before Deep RL.
- Apache-2.0.

If a decision appears problematic, explain the issue, alternatives, and consequences before proposing a change.

## 15.2 Work Incrementally

- Work one milestone at a time.
- Inspect the existing repository before modifying files.
- Never overwrite existing work blindly.
- Do not implement the entire roadmap at once.
- Do not introduce abstractions without a demonstrated need.
- Write tests alongside implementation.
- Update documentation as the architecture evolves.

## 15.3 Explain Before Implementing

For each milestone:

1. Explain the objective.
2. Identify the required files.
3. Explain the architecture.
4. Propose the implementation sequence.
5. Identify relevant risks.
6. Implement incrementally.
7. Run tests and builds.
8. Report actual results.
9. Update documentation.
10. Verify exit criteria.

Do not start a milestone with a large unexplained code dump.

## 15.4 Never Fabricate Validation

Never claim:

- Tests passed without running them.
- A build succeeded without executing it.
- Benchmarks improved without measurements.
- An implementation is mathematically correct without validation.

Clearly distinguish implemented, tested, and planned functionality.

## 15.5 Avoid Scope Creep

Do not prematurely introduce:

- Deep RL.
- PyTorch.
- A custom tensor engine.
- An automatic differentiation engine.
- Unnecessary external environment dependencies.
- Complex plugin systems.
- Premature distributed training infrastructure.

Build only what the current milestone requires.

---

# 16. Immediate Starting Point

The project should begin with **M0 — Repository and Build Infrastructure**.

Before writing implementation code:

1. Review this blueprint.
2. Review the complete roadmap.
3. Identify ambiguities, conflicts, and missing decisions.
4. Review the proposed repository structure.
5. Identify dependency and licensing risks.
6. Propose a concrete M0 implementation plan.
7. Wait for approval before beginning implementation.

The first objective is a minimal, clean, independently buildable C++20 core connected to an installable Python package.

Do not begin implementing RL algorithms in M0.

---

# 17. Guiding Principle

Phala should demonstrate more than the ability to implement reinforcement learning algorithms.

It should demonstrate:

- Understanding of reinforcement learning mathematics.
- Sound algorithm design.
- Strong Python engineering.
- Modern C++ systems programming.
- Numerical computing.
- Safe language interoperability.
- Testing and reproducibility.
- Performance engineering.
- Open-source collaboration.

**Build the foundations correctly. Validate the mathematics. Optimize only when evidence demands it. Keep the project open.**

**Phala — Actions, rewards, and the consequences that teach.**
