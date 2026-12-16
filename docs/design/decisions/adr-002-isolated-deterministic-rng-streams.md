# ADR-002: Isolated Deterministic `Rng` Streams

* **Status:** Accepted
* **Date:** 2026-12-16
* **Scope:** Randomness and reproducibility (`M1` – `M20`)

## Context

Sharing a single global PRNG across environments, exploration policies, and multi-seed evaluation harnesses causes subtle coupling: changing an agent's $\epsilon$-greedy tie-breaking or adding an extra evaluation episode shifts subsequent environment transitions, breaking controlled ablations.

## Decision

1. **Explicit Stream Isolation:** Every stochastic component (`Environment`, `BasePolicy`, and `Agent`) owns its own `phala::random::Rng` instance initialized from an explicit `Seed`.
2. **Deterministic Sub-Stream Spawning:** Child streams are derived deterministically via `Rng::spawn()` rather than reading global OS entropy unless `seed=None` is explicitly passed.
3. **Decoupled Evaluation Seeding:** `evaluate_policy` accepts explicit seed lists (`EvalConfig.seeds`) and runs in deterministic mode by default without mutating training agent state or RNG cursors.

## Consequences

* **Positive:** Identical seeds produce bit-for-bit identical trajectories, Q-tables, and weight matrices across runs and platforms, while policy changes do not perturb environment stochasticity.
* **Trade-off:** Callers must pass explicit seeds when constructing multi-component experiments to guarantee full end-to-end determinism.