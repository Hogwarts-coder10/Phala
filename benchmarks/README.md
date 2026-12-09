## Phala v0.1.0 Benchmark Report

- **Python:** `3.14.10` | **C++ Standard:** `202002` | **OS/Arch:** `Linux x86_64`

### 1. Dynamic Programming Solver Latency (`phala.dp` vs. NumPy)

| Environment | States | Phala VI (ms) | VI Sweeps | Phala PI (ms) | PI Sweeps | NumPy VI (ms) | Speedup vs. NumPy |
|---|---:|---:|---:|---:|---:|---:|---:|
| FrozenLake (4x4, slippery) | 16 | 0.052 | 372 | 0.063 | 8 | 4.581 | **88.5x** |
| CliffWalking (4x12) | 48 | 0.022 | 15 | 11.223 | 15 | 0.191 | **8.9x** |
| GridWorld (20x20, stochastic) | 400 | 0.610 | 57 | 5.617 | 28 | 10.925 | **17.9x** |

### 2. Tabular Control & Planning Rollout Throughput (`CliffWalking`, 2,000 Episodes)

| Agent | Total Steps | Wall Time (ms) | Episodes / sec | Steps / sec | Final-50 Avg Return |
|---|---:|---:|---:|---:|---:|
| QLearning (C++ loop) | 54,773 | 10.06 | 198,858 | 5,446,012 | -43.30 |
| SARSA (C++ loop) | 56,939 | 10.17 | 196,738 | 5,601,046 | -20.00 |
| ExpectedSARSA (C++ loop) | 55,027 | 10.61 | 188,432 | 5,184,432 | -25.94 |
| DoubleQLearning (C++ loop) | 61,116 | 12.00 | 166,728 | 5,094,879 | -22.02 |
| NStepSARSA n=4 (C++ loop) | 66,314 | 12.18 | 164,180 | 5,443,732 | -22.32 |
| MonteCarloControl (C++ loop) | 129,297 | 22.25 | 89,892 | 5,811,412 | -20.28 |
| DynaQ k=15 (C++ loop) | 50,424 | 14.58 | 137,210 | 3,459,330 | -32.80 |
| Pure-Python Q-Learning (baseline) | 53,972 | 247.89 | 8,068 | 217,729 | — |

> Native C++20 `QLearning.fit()` runs **24.6x faster** than an equivalent pure-Python step loop (5,446,012 vs. 217,729 steps/sec).

### 3. Dyna-Q Sample Efficiency (8x8 Barrier GridWorld, 35 Real Episodes)

| Planning Sweeps (`k`) | Real Episodes | Episodes to Solve (`>= 0.65`) | Final-10 Avg Return | Wall Time (ms) |
|---:|---:|---:|---:|---:|
| 0 | 35 | Not solved | 0.380 | 0.62 |
| 15 | 35 | 9 | 0.688 | 0.29 |
| 25 | 35 | 4 | 0.686 | 0.35 |
