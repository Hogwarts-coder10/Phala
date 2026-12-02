
# Phala — Complete Development Roadmap

**Version:** 1.0  
**Date:** December 1, 2026  
**Status:** Master implementation roadmap

---

# 1. Project Overview

Phala is a from-scratch Reinforcement Learning library combining Python's flexibility with C++20 performance.

The project will be developed in two major stages:

- **Stage 1:** Classical Reinforcement Learning.
- **Stage 2:** Deep Reinforcement Learning.

Classical RL must be completed before Deep RL implementation begins.

## Finalized Technology Stack

| Component                | Technology            |
| ------------------------ | --------------------- |
| Core language            | C++20                 |
| Algorithm implementation | Python                |
| Numerical backend        | NumPy                 |
| Python bindings          | nanobind              |
| Build system             | CMake                 |
| Python packaging         | scikit-build-core     |
| Environment strategy     | Native implementation |
| Initial scope            | Classical RL          |
| License                  | Apache-2.0            |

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

- [ ] Create GitHub repository.
- [ ] Establish repository structure.
- [ ] Add Apache-2.0 LICENSE.
- [ ] Create README.md.
- [ ] Create ARCHITECTURE.md.
- [ ] Create ROADMAP.md.
- [ ] Create CONTRIBUTING.md.
- [ ] Create CHANGELOG.md.
- [ ] Configure CMake with C++20.
- [ ] Integrate nanobind.
- [ ] Configure scikit-build-core.
- [ ] Establish Python package structure.
- [ ] Configure GoogleTest.
- [ ] Configure pytest.
- [ ] Establish formatting and linting.
- [ ] Configure GitHub Actions CI.

### Deliverables

- Independently buildable C++ library.
- Importable Python package.
- Working C++ to Python function call.
- Initial CI pipeline.

### Exit Criteria

A fresh clone can build, install and import Phala in a clean environment.

The C++ core must also compile independently of Python.

---

## M1 — Core Types and Computational Foundations

**Objective:** Establish foundational types shared by all RL components.

### C++ Tasks

- [ ] Define core scalar types.
- [ ] Define state and action identifiers.
- [ ] Define reward representation.
- [ ] Define transition representation.
- [ ] Define termination and truncation flags.
- [ ] Implement error and validation utilities.
- [ ] Establish memory ownership conventions.
- [ ] Implement random-number infrastructure.
- [ ] Expose selected primitives through nanobind.

### Python Tasks

- [ ] Define corresponding Python interfaces.
- [ ] Establish type annotations.
- [ ] Define common result structures.
- [ ] Implement validation and error handling.
- [ ] Establish random seed management.

### Testing

- [ ] Type conversion tests.
- [ ] Boundary tests.
- [ ] Invalid-input tests.
- [ ] Seed reproducibility tests.
- [ ] C++ and Python interoperability tests.

### Exit Criteria

Core types and random infrastructure work independently and across the binding boundary.

---

## M2 — Space Abstractions

**Objective:** Establish how observations and actions are represented.

### Discrete Space

- [ ] Number of possible values.
- [ ] Sampling.
- [ ] Membership validation.
- [ ] Seeded sampling.
- [ ] Shape and metadata.

### Box Space

- [ ] Lower bounds.
- [ ] Upper bounds.
- [ ] Shape.
- [ ] Data type.
- [ ] Sampling.
- [ ] Membership validation.
- [ ] Bound validation.

### Additional Tasks

- [ ] Python space interfaces.
- [ ] C++ space primitives where useful.
- [ ] Serialization-friendly representations.
- [ ] Comprehensive tests.

### Exit Criteria

Phala can represent, sample and validate its initial observation and action spaces.

---

## M3 — MDP and Mathematical Foundations

**Objective:** Implement the mathematical representation needed by model-based RL.

### Tasks

- [ ] State space.
- [ ] Action space.
- [ ] Transition probabilities.
- [ ] Reward function.
- [ ] Discount factor.
- [ ] Initial-state distribution.
- [ ] Terminal-state definitions.
- [ ] Finite MDP representation.
- [ ] Transition validation.
- [ ] Reward validation.
- [ ] Model queries.

### Mathematical Foundations

- [ ] Markov property.
- [ ] Returns.
- [ ] State-value functions.
- [ ] Action-value functions.
- [ ] Bellman expectation equation.
- [ ] Bellman optimality equation.

### Exit Criteria

Construct and validate finite MDPs and independently verify their transition and reward definitions.

---

# PART II — ENVIRONMENT FRAMEWORK

## M4 — Environment Interface

**Objective:** Establish a consistent interaction protocol.

### Proposed Interface

```python
observation, info = env.reset(seed=42)

observation, reward, terminated, truncated, info = (
    env.step(action)
)
```

### Tasks

- [ ] Define environment base interface.
- [ ] Implement reset semantics.
- [ ] Implement step semantics.
- [ ] Define observation spaces.
- [ ] Define action spaces.
- [ ] Define episode lifecycle.
- [ ] Implement seeding.
- [ ] Implement termination handling.
- [ ] Implement truncation handling.
- [ ] Establish environment validation.
- [ ] Define optional environment metadata.

### Important Distinction

- `terminated`: The task has reached a terminal state.
- `truncated`: The episode ended because of an external cutoff.

Algorithms must correctly handle both conditions.

### Exit Criteria

A custom environment can be implemented and interacted with through the standard Phala interface.

---

## M5 — Native Environment Implementations

**Objective:** Build Phala's first environments.

### Environment 1: Multi-Armed Bandit

- [ ] Bandit base class.
- [ ] Number of arms.
- [ ] Reward distributions.
- [ ] Gaussian reward distribution.
- [ ] Bernoulli reward distribution.
- [ ] Seeded sampling.
- [ ] Reward statistics.
- [ ] Example agents.

### Environment 2: GridWorld

- [ ] Grid representation.
- [ ] Start position.
- [ ] Goal position.
- [ ] Obstacles.
- [ ] Action definitions.
- [ ] Transition dynamics.
- [ ] Reward structure.
- [ ] Terminal states.
- [ ] Optional stochastic transitions.
- [ ] Environment visualization.

### Potential Future Environments

- Random Walk.
- Frozen Lake.
- Cliff Walking.
- Blackjack.
- CartPole.

### Exit Criteria

Both initial environments support complete, reproducible episodes.

---

## M6 — Environment Testing and Validation

**Objective:** Make environments trustworthy before introducing algorithms.

### Tasks

- [ ] Test every valid action.
- [ ] Test invalid actions.
- [ ] Test boundary conditions.
- [ ] Test terminal states.
- [ ] Test truncation.
- [ ] Test reset behavior.
- [ ] Test seeded trajectories.
- [ ] Verify transition probabilities.
- [ ] Verify reward calculations.
- [ ] Test long-running episodes.

### Exit Criteria

Environments behave according to their documented mathematical definitions.

---

# PART III — CLASSICAL REINFORCEMENT LEARNING

## M7 — Policies and Action Selection

**Objective:** Separate action selection from learning algorithms.

### Initial Policies

1. Random Policy.
2. Greedy Policy.
3. Epsilon-Greedy Policy.
4. Softmax Policy.

### Tasks

- [ ] Define policy interface.
- [ ] Define action selection.
- [ ] Define action probabilities.
- [ ] Implement exploration.
- [ ] Implement exploitation.
- [ ] Support seeded policy randomness.
- [ ] Support policy configuration.
- [ ] Add policy tests.

### Important

A policy should expose action probabilities when required by an algorithm.

This is essential for Expected SARSA and importance-sampling-based methods.

### Exit Criteria

Policies work independently of agents and environments.

---

## M8 — Dynamic Programming

**Objective:** Implement model-based classical RL.

**Prerequisite:** Finite MDP representation.

### Policy Evaluation

- [ ] Iterative policy evaluation.
- [ ] Convergence tolerance.
- [ ] Maximum iteration limit.
- [ ] State-value calculation.

### Policy Improvement

- [ ] Greedy policy improvement.
- [ ] Action-value comparison.
- [ ] Tie-breaking strategy.

### Policy Iteration

- [ ] Evaluation and improvement loop.
- [ ] Convergence detection.
- [ ] Policy extraction.

### Value Iteration

- [ ] Bellman optimality updates.
- [ ] Convergence handling.
- [ ] Optimal value calculation.
- [ ] Optimal policy extraction.

### Modified Policy Iteration

- [ ] Partial policy evaluation.
- [ ] Policy improvement.
- [ ] Convergence handling.

### Testing

- [ ] Verify Bellman equations.
- [ ] Compare against analytically known solutions.
- [ ] Test convergence.
- [ ] Test deterministic and stochastic MDPs.
- [ ] Test edge cases.

### Exit Criteria

All algorithms produce correct solutions for known finite MDPs.

---

## M9 — Monte Carlo Methods

**Objective:** Implement learning from complete episodes without requiring a known transition model.

### Prediction

- [ ] First-Visit Monte Carlo.
- [ ] Every-Visit Monte Carlo.
- [ ] Return calculation.
- [ ] Incremental mean updates.

### Control

- [ ] On-Policy Monte Carlo Control.
- [ ] Exploring Starts.
- [ ] Epsilon-Soft policies.

### Off-Policy Methods

- [ ] Importance Sampling.
- [ ] Ordinary Importance Sampling.
- [ ] Weighted Importance Sampling.
- [ ] Off-Policy Prediction.
- [ ] Off-Policy Control.

### Testing

- [ ] Validate returns.
- [ ] Validate first-visit logic.
- [ ] Validate every-visit logic.
- [ ] Validate importance weights.
- [ ] Validate terminal episode handling.
- [ ] Run statistical convergence experiments.

### Exit Criteria

Monte Carlo prediction and control work correctly on native environments.

---

## M10 — Temporal Difference Learning

**Objective:** Implement bootstrapping-based model-free learning.

### TD Prediction

- [ ] TD(0).
- [ ] n-Step TD.

### On-Policy Control

- [ ] SARSA.
- [ ] Expected SARSA.

### Off-Policy Control

- [ ] Q-Learning.
- [ ] Double Q-Learning.

### Eligibility Traces

- [ ] Eligibility trace representation.
- [ ] TD(lambda).
- [ ] SARSA(lambda).

### Testing

- [ ] Verify each update equation.
- [ ] Verify terminal-state behavior.
- [ ] Verify truncation behavior.
- [ ] Compare algorithms on common environments.
- [ ] Evaluate multiple random seeds.
- [ ] Plot learning curves.
- [ ] Measure stability.

### Exit Criteria

All initial TD algorithms pass mathematical tests and demonstrate expected behavior in controlled experiments.

---

## M11 — Planning Algorithms

**Objective:** Extend classical learning with planning from learned models.

### Dyna-Q

- [ ] Model learning.
- [ ] Real interaction updates.
- [ ] Simulated planning updates.
- [ ] Planning step configuration.

### Prioritized Sweeping

- [ ] Predecessor tracking.
- [ ] Priority queue.
- [ ] Priority updates.
- [ ] Planning loop.
- [ ] Convergence tests.

### Exit Criteria

Planning algorithms improve learning performance in suitable environments, with correctness verified independently.

---

# PART IV — TRAINING AND EXPERIMENTATION

## M12 — Agent Architecture

**Objective:** Establish the relationship between policies, algorithms and agents.

### Tasks

- [ ] Define agent interface.
- [ ] Define action selection.
- [ ] Define experience handling.
- [ ] Define learning/update interface.
- [ ] Separate algorithm state from environment state.
- [ ] Support policy replacement.
- [ ] Support reproducible agent initialization.

### Architecture Principle

Agent = learning algorithm + policy + internal learning state.

Avoid forcing every algorithm into an unnecessarily complicated class hierarchy.

### Exit Criteria

Agents can interact with environments without training logic being tightly coupled to environment implementation.

---

## M13 — Training Framework

**Objective:** Provide a unified way to train agents.

### Tasks

- [ ] Trainer abstraction.
- [ ] Episode execution.
- [ ] Training loop.
- [ ] Step limits.
- [ ] Episode limits.
- [ ] Reward accumulation.
- [ ] Training callbacks.
- [ ] Logging.
- [ ] Checkpoint hooks.
- [ ] Configurable stopping criteria.

### Exit Criteria

Different algorithms can use a common training interface.

---

## M14 — Evaluation Framework

**Objective:** Separate training performance from evaluation performance.

### Tasks

- [ ] Evaluation episodes.
- [ ] Deterministic evaluation options.
- [ ] Policy evaluation.
- [ ] Mean reward.
- [ ] Reward variance.
- [ ] Episode length.
- [ ] Success rate.
- [ ] Multiple random seeds.
- [ ] Comparison utilities.

### Exit Criteria

Algorithms can be evaluated independently and compared fairly.

---

## M15 — Experiment Management

**Objective:** Make RL experiments reproducible and understandable.

### Tasks

- [ ] Experiment configurations.
- [ ] Seed tracking.
- [ ] Hyperparameter recording.
- [ ] Environment configuration recording.
- [ ] Training history.
- [ ] Metrics storage.
- [ ] Checkpoint management.
- [ ] Experiment metadata.
- [ ] Results export.

### Exit Criteria

An experiment can be reproduced from its recorded configuration and seed.

---

## M16 — Visualization and Analysis

**Objective:** Make the learning process inspectable.

### Implement

- [ ] Reward curves.
- [ ] Moving-average reward.
- [ ] Episode-length curves.
- [ ] State-value visualization.
- [ ] Q-value visualization.
- [ ] GridWorld policy visualization.
- [ ] Action distribution plots.
- [ ] Experiment comparisons.

Matplotlib should remain optional.

### Exit Criteria

Users can inspect learning behavior and compare experiments without writing their own plotting infrastructure.

---

# PART V — PERFORMANCE AND RELEASE ENGINEERING

## M17 — C++ Acceleration Audit

**Objective:** Identify what genuinely benefits from C++ acceleration.

Do not translate everything into C++.

Profile the Python implementation first.

### Potential Acceleration Targets

- Random sampling.
- Environment transition kernels.
- Large tabular update operations.
- Batch computations.
- Repeated numerical operations.

### Tasks

- [ ] Establish Python performance baselines.
- [ ] Profile algorithms.
- [ ] Identify bottlenecks.
- [ ] Implement selected C++ kernels.
- [ ] Expose batch-oriented APIs.
- [ ] Minimize boundary crossings.
- [ ] Measure binding overhead.
- [ ] Compare equivalent Python/C++ implementations.
- [ ] Add performance regression benchmarks.

### Exit Criteria

Every accelerated component has a demonstrated and reproducible performance benefit.

---

## M18 — Memory, Reliability and Robustness

**Objective:** Prepare the implementation for wider usage.

### Tasks

- [ ] C++ AddressSanitizer testing.
- [ ] UndefinedBehaviorSanitizer testing.
- [ ] Memory leak testing.
- [ ] Ownership/lifetime testing.
- [ ] Python exception propagation.
- [ ] Input validation.
- [ ] Long-run environment tests.
- [ ] Large-state-space tests.
- [ ] Serialization validation.
- [ ] Thread-safety review where relevant.

### Exit Criteria

No known critical memory-safety, ownership or reliability defects remain in supported workflows.

---

## M19 — Documentation and API Stabilization

**Objective:** Turn the implementation into a usable library.

### Tasks

- [ ] API reference.
- [ ] Installation guide.
- [ ] Architecture documentation.
- [ ] Mathematical documentation.
- [ ] Algorithm documentation.
- [ ] Environment documentation.
- [ ] Tutorials.
- [ ] Examples.
- [ ] Troubleshooting.
- [ ] Contribution guide.
- [ ] Versioning policy.
- [ ] Deprecation policy.

### Exit Criteria

A new user can install Phala, understand its concepts, run an example and implement a basic custom environment.

---

## M20 — Classical RL Release

**Objective:** Deliver the first stable version of Phala.

### Tasks

- [ ] Complete required Classical RL algorithms.
- [ ] Complete initial native environments.
- [ ] Complete testing.
- [ ] Complete documentation.
- [ ] Complete benchmarks.
- [ ] Verify GPL compliance.
- [ ] Verify third-party dependency licenses.
- [ ] Test clean installation.
- [ ] Build source distribution.
- [ ] Build platform wheels where supported.
- [ ] Publish release notes.
- [ ] Publish package to PyPI.
- [ ] Create GitHub release.

### Exit Criteria

Phala provides a documented, tested, installable and reproducible Classical RL framework.

---

# PART VI — DEEP REINFORCEMENT LEARNING

Deep RL begins only after the Classical RL release.

## M21 — Deep RL Architecture Research

**Objective:** Decide how Phala should represent and execute neural networks.

### Investigate

- [ ] Tensor representation.
- [ ] Tensor memory management.
- [ ] Numerical backend options.
- [ ] Automatic differentiation.
- [ ] Gradient computation.
- [ ] Optimizer interfaces.
- [ ] CPU/GPU execution.
- [ ] Model serialization.
- [ ] Integration with existing Python/C++ architecture.

Do not commit to a custom tensor engine prematurely.

Evaluate whether a mature external numerical framework is more appropriate.

### Exit Criteria

A documented architecture decision for Deep RL.

---

## M22 — Function Approximation Infrastructure

### Implement

- [ ] Function approximator interface.
- [ ] Prediction interface.
- [ ] Gradient interface.
- [ ] Model parameters.
- [ ] Optimizer integration.
- [ ] Model persistence.

### Exit Criteria

Value functions and policies can use parameterized approximators.

---

## M23 — Replay Buffers and Sampling

### Implement

- [ ] Experience representation.
- [ ] Replay buffer.
- [ ] Circular buffer.
- [ ] Batch sampling.
- [ ] Prioritized replay.
- [ ] Memory management.
- [ ] Serialization.

### Exit Criteria

Experience can be stored, sampled and reused efficiently.

---

## M24 — Deep Q-Networks

### Implement

- [ ] DQN.
- [ ] Target networks.
- [ ] Experience replay integration.
- [ ] Double DQN.
- [ ] Dueling DQN.
- [ ] Optional prioritized experience replay integration.

### Exit Criteria

DQN learns on appropriate benchmark environments and passes reproducibility tests.

---

## M25 — Policy Gradient Methods

### Implement

- [ ] REINFORCE.
- [ ] Baseline methods.
- [ ] Advantage estimation.
- [ ] Policy distributions.
- [ ] Gradient-based updates.

### Exit Criteria

Policy-gradient methods pass mathematical and experimental validation.

---

## M26 — Actor-Critic Methods

### Implement

- [ ] Actor-Critic.
- [ ] Advantage Actor-Critic.
- [ ] Generalized Advantage Estimation.
- [ ] PPO.
- [ ] Additional methods as justified.

### Exit Criteria

Actor-Critic and PPO work on appropriate benchmark tasks.

---

## M27 — Deep RL Optimization and Release

### Tasks

- [ ] Profile tensor operations.
- [ ] Profile memory usage.
- [ ] Optimize data movement.
- [ ] Evaluate CPU/GPU performance.
- [ ] Benchmark against established implementations.
- [ ] Improve model serialization.
- [ ] Document algorithms.
- [ ] Publish Deep RL release.

### Exit Criteria

Deep RL functionality is documented, tested and independently benchmarked.

---

# 3. CROSS-CUTTING ENGINEERING REQUIREMENTS

These requirements apply throughout development.

## Testing

- GoogleTest for C++.
- pytest for Python.
- Mathematical reference tests.
- Integration tests.
- Statistical tests.
- Reproducibility tests.
- Cross-language reference comparisons.

## CI

Initial target platforms:

- Linux.
- Windows.

Add macOS when the build and dependency matrix justifies it.

## Code Quality

C++:

- C++20.
- RAII.
- Const correctness.
- Clear ownership.
- Sanitizers.
- Consistent formatting.

Python:

- Type annotations.
- Clear interfaces.
- Docstrings.
- pytest.
- Consistent formatting and linting.

## Performance

Follow this process:

1. Establish baseline.
2. Profile.
3. Identify bottleneck.
4. Implement optimization.
5. Benchmark.
6. Add regression testing.

## Documentation

Every public feature should have:

- Purpose.
- Mathematical explanation where applicable.
- API documentation.
- Usage example.
- Tests.

---

# 4. MILESTONE DEPENDENCY ORDER

The intended development sequence is:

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

Some milestones can overlap when their interfaces are stable.

This dependency diagram expresses logical dependencies, not a rigid calendar.

---

# 5. DEFINITION OF DONE

A milestone is not complete merely because its code exists.

It is complete when:

1. Implementation is present.
2. Public behavior is documented.
3. Unit tests pass.
4. Integration tests pass where applicable.
5. Edge cases are covered.
6. Mathematical correctness is validated where relevant.
7. Reproducibility is checked where relevant.
8. Performance claims are supported by benchmarks.
9. CI passes.
10. No known critical defect blocks the feature.

---

# 6. PROJECT PRINCIPLES

1. Classical RL before Deep RL.
2. Python algorithms, C++ acceleration.
3. NumPy as the initial numerical backend.
4. C++ core independent of Python.
5. Native environments.
6. Correct mathematics before optimization.
7. Reproducibility as a first-class requirement.
8. Minimal dependencies.
9. No premature abstractions.
10. No unsupported performance claims.
11. Apache-2.0.
12. Build incrementally and document decisions.

---

# 7. IMMEDIATE NEXT ACTION

Start with M0.

Do not attempt to implement every milestone at once.

The first concrete objective is:

A clean C++20 project, a working nanobind extension,
a Python package built with scikit-build-core,
and automated tests proving that the complete build works.

Only after M0 is stable should implementation proceed to M1.

---

# FINAL PROJECT STATEMENT

Phala is a from-scratch Reinforcement Learning library combining
Python's flexibility with C++20 performance.

It begins with classical Reinforcement Learning, emphasizing
mathematical correctness, transparent implementations,
reproducibility, and carefully measured acceleration.

Its future direction is Deep Reinforcement Learning.

It is released under Apache-2.0, with the intention
that improvements to distributed derivatives remain open
and accessible to the community.

Guiding philosophy:

"Understand the mathematics. Build the machinery.
Measure the performance. Share the improvements."
