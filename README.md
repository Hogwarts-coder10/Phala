<p align="center"> <img src="docs/phala-rowan-medium-italic.svg" alt="Phala Logo" width="100%"> </p>

# Phala

**Phala** is a hybrid **C++20 + Python** reinforcement learning library built for **first-principles clarity**, **zero-copy memory efficiency**, and **white-box state-level explainability**.

Instead of hiding Bellman updates and Q-table transitions behind opaque training loops, every solver, feature extractor, and agent in Phala runs its hot path in modern C++20 (`phala._core` via `nanobind`), exposes zero-copy NumPy array views, and ships with a unified `.explain(state)` diagnostic API that decomposes exact Bellman expectations, action advantages, empirical visit uncertainty, feature norms, and learned world-model predictions.

---

## Key Capabilities

* **Exact Dynamic Programming (`phala.dp`):**
  * `PolicyEvaluation`, `PolicyIteration`, and Gauss-Seidel `ValueIteration` operating over sparse transition adjacency lists in C++20.
  * `.explain(state)` breaks down every action's Q-value into individual stochastic transition branches $(s' \mid s, a)$ with probabilities, immediate rewards, discounted future values, and action advantages.
* **Standalone Exploration Policies (`phala.policies`):**
  * Decoupled C++20 action-selection strategies: `RandomPolicy`, `GreedyPolicy` (with uniform tie-breaking), `EpsilonGreedyPolicy`, and numerically stable `SoftmaxPolicy` (Boltzmann exploration).
  * Configurable static parameters or `PolicySchedule` exponential/linear episode decay, `.explain(q_values)` entropy diagnostics, and plug-and-play `policy=` composition across agents.
* **Model-Free Tabular Control (`phala.agents`):**
  * On-policy & off-policy control: `MonteCarloControl` (first-visit and every-visit), `OffPolicyMonteCarloControl` (ordinary and weighted importance sampling with behavior-policy coverage validation), `SARSA`, `QLearning`, `ExpectedSARSA`, and `DoubleQLearning`.
  * Native C++20 rollout loops for all built-in environments plus seamless fallback for custom pure-Python `Environment` subclasses.
  * `.explain(state)` reports per-action Q-values (`Q_A` and `Q_B` for Double Q-Learning), advantages, visit counts $N(s, a)$, policy entropy, and epistemic uncertainty $1 / \sqrt{N(s) + 1}$.
* **Eligibility Traces & Multi-Step TD (`phala.agents`):**
  * Backward-view eligibility traces with `"accumulating"` and `"replacing"` modes: `SARSALambda` ($\text{SARSA}(\lambda)$) and `WatkinsQLambda` (cutting traces on non-greedy exploratory actions).
  * Forward-view `NStepSARSA` ($n \ge 1$) with circular trajectory buffering and clean terminal/truncated tail flushing.
* **Model-Based Planning (`phala.agents`):**
  * `DynaQ` combining direct Q-learning updates, an empirical tabular world model $\hat{M}(s, a) \to (r, s', \text{terminated})$, and $k$ simulated planning sweeps per real environment step.
  * `PrioritizedSweeping` maintaining reverse predecessor graphs and a max-heap priority queue ordered by Bellman error $|\Delta|$ to propagate high-error updates backward in a single transition.
* **Linear Function Approximation & Continuous Control (`phala.features`, `phala.agents`, `phala.env`):**
  * C++20 feature extractors: Sutton & Barto asymmetric multi-tiling `TileCoding` ($O(m)$ sparse active tile updates) and normalized grid `RBFFeatures` with optional bias term.
  * `SemiGradientSarsaLambda` with sparse active eligibility traces, zero-copy `weights` and `eligibility_traces` NumPy views, native C++20 rollout loops for `CartPole` and `MountainCar`, and `.explain(state)` feature-norm and action-advantage diagnostics.
* **C++20 Deep RL Core (`phala.nn`, `phala.replay`, `phala.agents`):**
  * Dependency-free 1D/2D `Tensor` and reverse-mode autograd engine with `MLP`, `Adam`, gradient clipping, target-network sync, zero-copy NumPy views via `nanobind`, and portable `matmul` auto-vectorization (`PHALA_RESTRICT`).
  * Flat contiguous SoA `ReplayBuffer` and SumTree-backed `PrioritizedReplayBuffer` with stratified sampling, explicit `set_beta()`, and normalized importance-sampling weights.
  * Value-based and policy-gradient agents with white-box `.explain(state)` diagnostics: `DQN`, `DoubleDQN`, `DuelingDQN`, `REINFORCE` (with optional baseline), `A2C`, and `PPO` (PPO-Clip with shared `compute_gae(...)`).
  * Safe, dependency-free `.npz` + JSON checkpoint serialization (`save()` / `load()`, `allow_pickle=False`) across all Deep RL agents.
* **Classic, Continuous & Custom Environments (`phala.env`):**
  * Discrete tabular benchmarks (`GridWorld`, `FrozenLake`, `CliffWalking`, `MultiArmedBandit`, `TabularMDP` / `MdpEnvironment`) and continuous `Box`-space control benchmarks (`CartPole`, `MountainCar`) with explicit `terminated` vs. `truncated` semantics and reproducible `SeedManager` / `CppRng` streams.
* **Training Orchestration, Evaluation & Experiment Tracking (`phala.training`, `phala.evaluation`):**
  * `Trainer` orchestrating chunked C++20 `.fit()` rollouts with `EarlyStoppingCallback`, `EvalCallback` (periodic evaluation + best Q-table restoration), and `CheckpointCallback`.
  * Decoupled `evaluate_policy` (`EvalConfig`, `EvalMetrics`) for deterministic or multi-seed evaluation without mutating agent parameters.
  * JSON + `.npz` checkpointing (`save_checkpoint`, `load_checkpoint`) and `ExperimentTracker` for reproducible multi-run comparison.
* **3-Layer White-Box Visualization (`phala.visualization`):**
  * **Layer 1 (Zero extra dependencies):** `format_policy_grid` and `format_value_grid` for instant Unicode arrow and value tables in any terminal.
  * **Layer 2 (`pip install "phala[plots]"`):** Headless Matplotlib (`Agg`) `plot_learning_curves` with rolling means and $\pm 1\sigma$ bands across seeds.
  * **Layer 3 (`pip install "phala[interactive]"`):** Standalone Plotly HTML `plot_value_heatmap` and `plot_gridworld_policy` with per-cell Q-value, visit-count, and policy-entropy hover tooltips.

---

## Installation

### From Source (Editable or Wheel)

Requires a C++20 compiler (`GCC >= 11`, `Clang >= 14`, or `MSVC >= 19.30`), CMake $\ge 3.21$, and Python $\ge 3.10$.

```bash
git clone https://github.com/Hogwarts-coder10/Phala.git
cd Phala
pip install --no-build-isolation -e .
```

Optional visualization dependencies (zero GUI toolkits required):

```bash
pip install "phala[plots]"        # Headless Matplotlib + Agg static plots
pip install "phala[interactive]"  # Standalone Plotly HTML interactive heatmaps
pip install "phala[viz]"          # Both static and interactive layers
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

### 3. Eligibility Traces & Prioritized Sweeping Planning

```python
import numpy as np
from phala.agents import EpsilonSchedule, PrioritizedSweeping, SARSALambda
from phala.env import GridWorld

# Replacing-trace SARSA(lambda) on 4x4 GridWorld
gw = GridWorld(4, 4, (0, 0), (3, 3), obstacles=[(1, 1)], step_reward=-0.04, slip_prob=0.0, seed=42)
sched = EpsilonSchedule(initial_epsilon=1.0, min_epsilon=0.05, decay_rate=0.98)

sarsa_l = SARSALambda(
    16, 4, learning_rate=0.2, discount_factor=0.99, lam=0.8, trace_mode="replacing", schedule=sched, seed=7
).fit(gw, episodes=250)
print("SARSA(lambda) avg return:", np.mean(sarsa_l.history["episode_returns"][-30:]))

# Prioritized Sweeping on an 8x8 barrier maze
wall = [(1, 4), (2, 4), (3, 4), (4, 4), (5, 4), (6, 4)]
maze = GridWorld(8, 8, (0, 0), (7, 7), obstacles=wall, step_reward=-0.02, slip_prob=0.0, seed=5)
ps_sched = EpsilonSchedule(initial_epsilon=0.15, min_epsilon=0.05, decay_rate=0.98)

ps = PrioritizedSweeping(
    64, 4, planning_steps=25, priority_threshold=1e-4, learning_rate=0.25, discount_factor=0.99, schedule=ps_sched, seed=21
).fit(maze, episodes=20)
print("PrioritizedSweeping summary:", ps.explain(0)["summary"])
```

### 4. Standalone Exploration Policies & Off-Policy Importance Sampling (`phala.policies`)

```python
import numpy as np
from phala.agents import ExpectedSARSA, OffPolicyMonteCarloControl
from phala.env import GridWorld
from phala.policies import GreedyPolicy, PolicySchedule, RandomPolicy, SoftmaxPolicy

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
print("Policy entropy at state 0:", agent.explain(0)["policy_entropy"])

# Off-policy Monte Carlo control via Weighted Importance Sampling from a random behavior policy
gw3 = GridWorld(3, 3, (0, 0), (2, 2), step_reward=-0.04, slip_prob=0.0, seed=42)
opmc = OffPolicyMonteCarloControl(9, 4, discount_factor=0.99, weighted=True, policy=RandomPolicy(4, seed=123), seed=123)
opmc.fit(gw3, episodes=1500)
```

### 5. Orchestrated Training, Multi-Seed Evaluation & Interactive Visualization

```python
from phala.agents import EpsilonSchedule, PrioritizedSweeping
from phala.env import GridWorld
from phala.evaluation import EvalConfig, evaluate_policy
from phala.training import EarlyStoppingCallback, EvalCallback, Trainer, TrainerConfig
from phala.visualization import format_policy_grid, plot_gridworld_policy

env = GridWorld(4, 4, (0, 0), (3, 3), obstacles=[(1, 1)], step_reward=-0.04, slip_prob=0.0, seed=42)
sched = EpsilonSchedule(initial_epsilon=0.2, min_epsilon=0.05, decay_rate=0.98)
agent = PrioritizedSweeping(16, 4, planning_steps=15, learning_rate=0.3, discount_factor=0.99, schedule=sched, seed=21)

trainer = Trainer(
    config=TrainerConfig(total_episodes=200, chunk_size=10),
    callbacks=[
        EvalCallback(eval_env=lambda: GridWorld(4, 4, (0, 0), (3, 3), obstacles=[(1, 1)], slip_prob=0.0, seed=99), eval_every=10),
        EarlyStoppingCallback(target_return=0.72, window=10, min_episodes=15),
    ],
)
result = trainer.train(agent, env)

metrics = evaluate_policy(agent, env, EvalConfig(episodes=10, seeds=[10, 20], success_threshold=0.7))
print(f"Stopped at ep {result.episodes_completed} | Eval mean return: {metrics.mean_return:.3f}")
print(format_policy_grid(agent.q_table, 4, 4, obstacles=[(1, 1)], goal=(3, 3)))
plot_gridworld_policy(agent.q_table, 4, 4, visit_counts=agent.visit_counts, obstacles=[(1, 1)], goal=(3, 3), save_html="policy.html")
```

### 6. Linear Function Approximation on Continuous Environments (`CartPole` & `MountainCar`)

```python
from phala.agents import EpsilonSchedule, SemiGradientSarsaLambda
from phala.env import MountainCar
from phala.evaluation import EvalConfig, evaluate_policy
from phala.features import TileCoding

env = MountainCar(max_steps=200, seed=7)
tc = TileCoding(
    low=env.observation_space.low,
    high=env.observation_space.high,
    tiles_per_dim=[8, 8],
    num_tilings=8,
)
sched = EpsilonSchedule(initial_epsilon=0.0, min_epsilon=0.0, decay_rate=1.0)
agent = SemiGradientSarsaLambda(
    extractor=tc,
    num_actions=3,
    learning_rate=0.5 / 8.0,
    discount_factor=1.0,
    lam=0.9,
    trace_mode="replacing",
    schedule=sched,
    seed=42,
).fit(env, episodes=120)

metrics = evaluate_policy(agent, env, EvalConfig(episodes=10, deterministic=True))
print(f"MountainCar eval mean return: {metrics.mean_return:.1f}")
obs0, _ = env.reset(seed=7)
print(agent.explain(obs0)["summary"])
```

### 7. Deep RL (`PPO`) & Checkpoint Serialization (`phala.agents`)

```python
from phala.agents import PPO, PPOConfig
from phala.env import CartPole

env = CartPole(max_steps=500, seed=42)
agent = PPO(
    state_dim=4,
    num_actions=2,
    config=PPOConfig(hidden_sizes=(64, 64), activation="tanh", seed=42),
)
agent.fit(env, episodes=150)

# Save config, training counters, and actor/critic weights
agent.save("checkpoints/ppo_cartpole.npz")

# Restore into a fresh agent with strict agent_type and shape validation
restored = PPO.load("checkpoints/ppo_cartpole.npz")
obs0, _ = env.reset(seed=42)
info = restored.explain(obs0)
print(f"Greedy action: {info['greedy_action']} | V(s0): {info['state_value']:.3f}")
```

---

## Performance Highlights

Built on a zero-copy C++20 core (`phala._core`), Phala delivers:

* **Up to 104.5x faster** Value Iteration than dense NumPy (`0.064 ms` vs. `6.676 ms` on `FrozenLake`).
* **5.18M+ steps/sec** (`24.7x` faster than pure Python) for native C++20 tabular control loops on `CliffWalking`.
* **4 real episodes** to solve an $8 \times 8$ barrier maze using `DynaQ(planning_steps=25)`.

**Deep RL on `CartPole` (CPU, portable C++20 `-O3` with `PHALA_RESTRICT`):**

| Agent | Wall Time | Throughput | Eval Return | Solved At |
| :--- | :---: | :---: | :---: | :---: |
| `DQN` | `0.67s` | `11,704 step/s` | `141.1 ± 17.6` | `None` |
| `REINFORCE` | `1.15s` | `52,460 step/s` | `500.0 ± 0.0` | `273` |
| `A2C` | `1.17s` | `47,561 step/s` | `500.0 ± 0.0` | `263` |
| `PPO` | `3.29s` | `34,911 step/s` | `500.0 ± 0.0` | `116` |

See [`benchmarks/README.md`](benchmarks/README.md) for full methodology, hardware specs, and complete tables, or run `python benchmarks/run_benchmarks.py`.

---

## License

Apache License 2.0 — Copyright (c) 2026 V SS Karthik.