## Benchmarks (Phala v0.5.0 — CPU FP64)

Measured on Linux `7.3.11-arch1-2` (`x86_64`, 22 logical CPUs), Python `3.14.10`, NumPy `2.5.5`, C++20 (`202002`).

### Core Throughput (`run_benchmarks.py`, 7 runs)

| Category | Workload | Mean (ms) | Median (ms) | Throughput |
| :--- | :--- | ---: | ---: | ---: |
| Environment | `GridWorld (10x10) step()` | 42.21 | 42.00 | **592,346** steps/sec |
| Environment | `CartPole step()` | 45.18 | 45.09 | **553,311** steps/sec |
| Environment | `MountainCar step()` | 44.12 | 44.11 | **566,636** steps/sec |
| Tabular Agents | `QLearning.fit() (1k eps)` | 9.16 | 9.13 | **5,162,720** steps/sec |
| Tabular Agents | `SARSALambda.fit() (1k eps)` | 11.81 | 11.79 | **4,079,898** steps/sec |
| Planning Agents | `PrioritizedSweeping.fit() (400 eps)` | 23.11 | 23.06 | **615,448** steps/sec |
| Orchestration | `Trainer.train() (chunk=100)` | 9.90 | 9.86 | **4,774,414** steps/sec |
| Linear FA | `SemiGradientSarsaLambda + TileCoding (MountainCar)` | 16.29 | 16.21 | **1,902,324** steps/sec |
| Linear FA | `SemiGradientSarsaLambda + RBFFeatures (CartPole)` | 38.39 | 38.16 | **304,489** steps/sec |
| Memory Boundary | `Zero-copy agent.weights view (50k reads)` | 23.66 | 23.72 | **2,113,536** reads/sec |

### Deep RL Agents — CartPole (`bench_deep_rl.py`)

| Agent | Wall Time | Throughput | Eval Return (20 eps) | Solved (MA20 ≥ 475) |
| :--- | ---: | ---: | ---: | :--- |
| `DQN` | 0.67s | 11,714.6 step/s | 141.1 ± 17.6 | Not reached (250 eps) |
| `REINFORCE` | 1.16s | 52,169.0 step/s | **500.0 ± 0.0** | Ep 273 |
| `A2C` | 1.15s | 48,247.2 step/s | **500.0 ± 0.0** | Ep 263 |
| `PPO` | 3.26s | 35,253.7 step/s | **500.0 ± 0.0** | Ep 116 |

### `phala.nn` Micro-Benchmarks (`bench_nn_ops.py`)

- **Python ↔ C++ boundary (`from_numpy` / `to_numpy`):** `0.0005 ms` (1×4 to 64×4), `0.0009 ms` (`from_numpy_256x4`).
- **MLP (32):** `0.0023 ms` fwd / `0.0041 ms` MSE fwd+bwd / `0.0056 ms` PG fwd+bwd at bs=1; `0.0414 ms` / `0.0519 ms` / `0.0551 ms` at bs=64; `0.1647 ms` / `0.2008 ms` / `0.2145 ms` at bs=256.
- **MLP (64×64):** `0.0046 ms` fwd / `0.0086 ms` MSE fwd+bwd / `0.0098 ms` PG fwd+bwd at bs=1; `0.1993 ms` / `0.3465 ms` / `0.3431 ms` at bs=64; `1.0932 ms` / `1.6711 ms` / `1.7757 ms` at bs=256.
- **Memory check (1,000 fwd+bwd iters):** `0.72 KB` net growth, `1.34 KB` peak.

