# Phala v0.5.0 Benchmark Report

## Environment & Build Metadata

| Property | Value |
| :--- | :--- |
| `phala_version` | `0.5.0` |
| `phala_core_version` | `0.5.0` |
| `cpp_standard` | `202002` |
| `python_version` | `3.14.10` |
| `numpy_version` | `2.5.5` |
| `os` | `Linux 7.3.11-arch1-2` |
| `machine` | `x86_64` |
| `processor` | `unknown` |
| `cpu_count` | `22` |

## Workload Throughput & Latency Summary

| Category | Workload | Mean (ms) | Std (ms) | Median (ms) | Min–Max (ms) | Throughput |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: |
| Environment | `GridWorld (10x10) step()` | 42.21 | 0.47 | 42.00 | 41.79–43.15 | **592,346** steps/sec |
| Environment | `CartPole step()` | 45.18 | 0.33 | 45.09 | 44.96–45.90 | **553,311** steps/sec |
| Environment | `MountainCar step()` | 44.12 | 0.11 | 44.11 | 43.96–44.29 | **566,636** steps/sec |
| Tabular Agents | `QLearning.fit() (1k eps)` | 9.16 | 0.08 | 9.13 | 9.08–9.31 | **5,162,720** steps/sec |
| Tabular Agents | `SARSALambda.fit() (1k eps)` | 11.81 | 0.09 | 11.79 | 11.74–12.00 | **4,079,898** steps/sec |
| Planning Agents | `PrioritizedSweeping.fit() (400 eps)` | 23.11 | 0.15 | 23.06 | 22.97–23.42 | **615,448** steps/sec |
| Orchestration | `Trainer.train() (chunk=100)` | 9.90 | 0.13 | 9.86 | 9.81–10.18 | **4,774,414** steps/sec |
| Linear FA | `SemiGradientSarsaLambda + TileCoding (MountainCar)` | 16.29 | 0.17 | 16.21 | 16.13–16.54 | **1,902,324** steps/sec |
| Linear FA | `SemiGradientSarsaLambda + RBFFeatures (CartPole)` | 38.39 | 0.38 | 38.16 | 38.10–39.06 | **304,489** steps/sec |
| Memory Boundary | `Zero-copy agent.weights view (50k reads)` | 23.66 | 0.42 | 23.72 | 22.77–24.16 | **2,113,536** reads/sec |
