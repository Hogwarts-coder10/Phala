# ADR-001: Hybrid C++20 Core + Python API with `nanobind` and NumPy

* **Status:** Accepted
* **Date:** 2026-12-16
* **Scope:** Core runtime architecture (`v0.1.0` – `v0.2.0`)

## Context

Reinforcement learning algorithms require tight inner loops over environment transitions, Bellman backups, priority queues, eligibility traces, and sparse feature extractors, while researchers and students expect readable Python interfaces, NumPy interoperability, and zero-friction diagnostics. Pure Python loops bottleneck at a few thousand steps per second, whereas monolithic C++ frameworks obscure algorithmic structure.

## Decision

1. **Standalone C++20 Core (`libphala_core`):** Implement all RNG streams, environments, DP solvers, policies, feature extractors, and agent update/rollout loops in standard C++20 with zero external library dependencies.
2. **Batch-Oriented `nanobind` Bindings (`phala._core`):** Expose native `.fit_*()` methods that execute entire multi-episode training loops inside C++20, avoiding per-step Python/C++ boundary overhead during training.
3. **Zero-Copy NumPy Views:** Expose internal C++ buffers (`q_table`, `visit_counts`, `weights`, `eligibility_traces`) as read-only `nb::ndarray<nb::numpy, const T>` views tied to the C++ object lifetime via `nb::rv_policy::reference_internal`.

## Consequences

* **Positive:** Achieves $10^5$–$10^6$ steps/sec in C++20 while keeping Python wrappers concise, typed, and inspectable; verified cleanly under AddressSanitizer and UndefinedBehaviorSanitizer.
* **Trade-off:** Read-only NumPy views cannot be mutated directly via Python slice assignment; checkpoint restoration (`load_checkpoint`) performs validated shape checks followed by `ctypes.memmove` into the backing C++ buffer.