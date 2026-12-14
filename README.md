# Phala

**Phala** is a hybrid **C++20 + Python** reinforcement learning library built for **first-principles clarity**, **zero-copy memory efficiency**, and **white-box state-level explainability**.

Instead of hiding Bellman updates and Q-table transitions behind opaque training loops, every solver and agent in Phala runs its hot path in modern C++20 (`phala._core` via `nanobind`), exposes zero-copy NumPy array views, and ships with a unified `.explain(state)` diagnostic API that decomposes exact Bellman expectations, action advantages, empirical visit uncertainty, and learned world-model predictions.

---

## Key Capabilities

* **Exact Dynamic Programming (`phala.dp`):**
  * `PolicyEvaluation`, `PolicyIteration`, and Gauss-Seidel `ValueIteration` operating over sparse transition adjacency lists in C++20.
  * `.explain(state)` breaks down every action's Q-value into individual stochastic transition branches $(s' \mid s, a)$ with probabilities, immediate rewards, discounted future values, and action advantages.
* **Standalone Exploration Policies (`phala.policies`):**
  * Decoupled C++20 action-selection strategies: `RandomPolicy`, `GreedyPolicy` (with uniform tie-breaking), `EpsilonGreedyPolicy`, and numerically stable `SoftmaxPolicy` (Boltzmann exploration).
  * Configurable static parameters or `PolicySchedule` exponential/linear episode decay, `.explain(q_values)` entropy diagnostics, and plug-and-play `policy=` composition across all agents.
* **Model-Free Tabular Control (`phala.agents`):**
  * `MonteCarloControl` (first-visit and every-visit), `SARSA`, `QLearning`, `ExpectedSARSA`, and `DoubleQLearning`.
  * Native C++20 rollout loops for all built-in environments plus seamless fallback for custom pure-Python `Environment` subclasses.
  * `.explain(state)` reports per-action Q-values (`Q_A` and `Q_B` for Double Q-Learning), advantages, visit counts $N(s, a)$, policy entropy, and epistemic uncertainty $1 / \sqrt{N(s) + 1}$.
* **Multi-Step TD & Model-Based Planning (`phala.agents`):**
  * `NStepSARSA` ($n \ge 1$) with circular trajectory buffering and clean terminal/truncated tail flushing.
  * `DynaQ` combining direct Q-learning updates, an empirical tabular world model $\hat{M}(s, a) \to (r, s', \text{terminated})$, and $k$ simulated planning sweeps per real environment step—plus `.learned_model` and model-augmented `.explain(state)`.
* **Classic & Custom Environments (`phala.env`):**
  * Deterministic and stochastic `GridWorld`, `FrozenLake` ($4 \times 4$ and $8 \times 8$), `CliffWalking`, `MultiArmedBandit`, and arbitrary `TabularMDP` / `MdpEnvironment` instances with explicit `terminated` vs. `truncated` step semantics and reproducible `SeedManager` / `CppRng` streams.

---

## Installation

### From Source (Editable or Wheel)

Requires a C++20 compiler (`GCC >= 11`, `Clang >= 14`, or `MSVC >= 19.30`), CMake $\ge 3.20$, and Python $\ge 3.11$.

```bash
git clone https://github.com/Hogwarts-coder10/Phala.git
cd Phala
pip install --no-build-isolation -e .
```

To build a standalone wheel:

```bash
pip install build
python -m build
```

---

## Quickstart

### 1. Exact Dynamic Programming & Bellman Decomposition

```python
from phala.dp import ValueIteration
from phala.env import CliffWalking

cliff = CliffWalking(seed=42)
solver = ValueIteration(theta=1e-10).solve(cliff.mdp)

# Inspect start state 36 (row=3, col=0)
exp = solver.explain(36)
print(exp["summary"])
for action in exp["actions"]:
    print(
        f"Action {action['action']}: Q={action['q_value']:.2f}, "
        f"Advantage={action['advantage']:.2f}, Optimal={action['is_optimal']}"
    )
```

### 2. Model-Free Control: On-Policy SARSA vs. Off-Policy Q-Learning

```python
import numpy as np
from phala.agents import EpsilonSchedule, QLearning, SARSA
from phala.env import CliffWalking

sched = EpsilonSchedule(initial_epsilon=0.1, min_epsilon=0.1, decay_rate=1.0)

sarsa = SARSA(48, 4, learning_rate=0.3, discount_factor=1.0, schedule=sched, seed=99).fit(
    CliffWalking(seed=7), episodes=600
)
qlearn = QLearning(48, 4, learning_rate=0.3, discount_factor=1.0, schedule=sched, seed=99).fit(
    CliffWalking(seed=7), episodes=600
)

print("SARSA safe-path avg return:     ", np.mean(sarsa.history["episode_returns"][-100:]))
print("Q-Learning cliff-edge avg return:", np.mean(qlearn.history["episode_returns"][-100:]))
```

### 3. Dyna-Q Planning & Internal World-Model Inspection

```python
from phala.agents import DynaQ, EpsilonSchedule
from phala.env import GridWorld

wall = [(1, 4), (2, 4), (3, 4), (4, 4), (5, 4), (6, 4)]
env = GridWorld(8, 8, (0, 0), (7, 7), obstacles=wall, step_reward=-0.02, slip_prob=0.0, seed=5)
sched = EpsilonSchedule(initial_epsilon=0.15, min_epsilon=0.05, decay_rate=0.98)

dyna = DynaQ(64, 4, planning_steps=20, learning_rate=0.25, schedule=sched, seed=21).fit(env, episodes=25)

exp = dyna.explain(0)
print(exp["summary"])
for act in exp["actions"]:
    print(act["action"], act["q_value"], act["learned_model"])
```

### 4. Standalone Exploration Policies & Agent Composition (`phala.policies`)

```python
import numpy as np
from phala.agents import ExpectedSARSA
from phala.env import GridWorld
from phala.policies import GreedyPolicy, PolicySchedule, SoftmaxPolicy

# Standalone policy diagnostics & tie-breaking
q_vals = np.array([0.4, 1.8, 1.8, -0.5])
greedy = GreedyPolicy(num_actions=4, seed=42)
print("Tie-broken probs:", greedy.action_probs(q_vals))  # [0.0, 0.5, 0.5, 0.0]

# Plug a scheduled Boltzmann (Softmax) policy directly into any agent
boltzmann = SoftmaxPolicy(
    num_actions=4,
    schedule=PolicySchedule(initial=1.0, minimum=0.05, decay_rate=0.985, mode="exponential"),
    seed=42,
)
env = GridWorld(rows=4, cols=4, seed=42)
agent = ExpectedSARSA(16, 4, learning_rate=0.2, discount_factor=0.99, policy=boltzmann, seed=42).fit(
    env, episodes=300
)

exp = agent.explain(0)
print(exp["summary"])
print("Policy entropy at state 0:", exp["policy_entropy"])
```

---

## Performance Highlights

Built on a zero-copy C++20 core (`phala._core`), Phala delivers:
- **Up to 104.5x faster** Value Iteration than dense NumPy (`0.064 ms` vs. `6.676 ms` on `FrozenLake`).
- **5.18M+ steps/sec** (`24.7x` faster than pure Python) for native C++20 tabular control loops on `CliffWalking`.
- **4 real episodes** to solve an $8 \times 8$ barrier maze using `DynaQ(planning_steps=25)`.

See [`benchmarks/README.md`](benchmarks/README.md) for full methodology, hardware specs, and complete tables, or run `python benchmarks/run_benchmarks.py`.

---

## License

Apache License 2.0 — Copyright (c) 2026 V SS Karthik.

