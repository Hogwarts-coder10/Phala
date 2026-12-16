# Phala v0.2.0 Benchmark Report (M17)

## Environment & Build Metadata

| Property | Value |
| :--- | :--- |
| `phala_version` | `0.2.0` |
| `phala_core_version` | `0.2.0` |
| `cpp_standard` | `202002` |
| `python_version` | `3.14.10` |
| `numpy_version` | `2.5.5` |
| `os` | `Linux 7.3.8-arch1-1` |
| `machine` | `x86_64` |
| `processor` | `unknown` |
| `cpu_count` | `22` |

## Workload Throughput & Latency Summary

| Category | Workload | Mean (ms) | Std (ms) | Median (ms) | Min–Max (ms) | Throughput |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: |
| Environment | `GridWorld (10x10) step()` | 42.83 | 0.17 | 42.78 | 42.63–43.16 | **583,740** steps/sec |
| Environment | `CartPole step()` | 45.75 | 1.75 | 44.97 | 44.55–49.41 | **546,499** steps/sec |
| Environment | `MountainCar step()` | 42.87 | 0.37 | 42.69 | 42.58–43.67 | **583,165** steps/sec |
| Tabular Agents | `QLearning.fit() (1k eps)` | 9.80 | 0.35 | 9.60 | 9.50–10.40 | **4,826,529** steps/sec |
| Tabular Agents | `SARSALambda.fit() (1k eps)` | 11.86 | 0.03 | 11.86 | 11.82–11.89 | **4,064,025** steps/sec |
| Planning Agents | `PrioritizedSweeping.fit() (400 eps)` | 23.82 | 0.11 | 23.86 | 23.58–23.91 | **597,089** steps/sec |
| Orchestration | `Trainer.train() (chunk=100)` | 10.34 | 0.29 | 10.27 | 10.12–10.97 | **4,575,095** steps/sec |
| Linear FA | `SemiGradientSarsaLambda + TileCoding (MountainCar)` | 17.78 | 0.11 | 17.72 | 17.67–17.99 | **1,742,817** steps/sec |
| Linear FA | `SemiGradientSarsaLambda + RBFFeatures (CartPole)` | 39.49 | 0.13 | 39.44 | 39.34–39.66 | **295,973** steps/sec |
| Memory Boundary | `Zero-copy agent.weights view (50k reads)` | 25.04 | 0.10 | 25.08 | 24.87–25.13 | **1,997,155** reads/sec |
