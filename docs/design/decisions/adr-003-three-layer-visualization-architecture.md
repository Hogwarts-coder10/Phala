# ADR-003: Three-Layer Headless-First Visualization Architecture

* **Status:** Accepted
* **Date:** 2026-12-16
* **Scope:** `phala.visualization` (`M9`, `M16`)

## Context

RL libraries frequently break in headless SSH sessions, CI pipelines, and Wayland/Linux compositors when visualization modules import GUI toolkits (`TkAgg`, `Qt5Agg`) at package import time or require heavy optional dependencies for basic inspection.

## Decision

Structure `phala.visualization` into three strictly decoupled layers:

1. **Layer 1 — Pure-Python Terminal Renderers (`format_policy_grid`, `format_value_grid`):** Zero external dependencies; renders Unicode directional arrows (`↑ → ↓ ←`) and formatted value tables directly to stdout/logs.
2. **Layer 2 — Headless Static Plots (`plot_learning_curves`):** Lazily imports `matplotlib` and forces `matplotlib.use("Agg")` before importing `pyplot`, rendering publication-ready rolling mean curves with $\pm 1\sigma$ confidence bands without requiring a display server.
3. **Layer 3 — Standalone Interactive HTML (`plot_value_heatmap`, `plot_gridworld_policy`):** Lazily imports `plotly` and exports self-contained HTML artifacts (`include_plotlyjs=True`) embedding per-state Q-value, advantage, visit-count, and policy-entropy hover tooltips.

## Consequences

* **Positive:** `import phala` has zero GUI or plotting overhead; all visualization functions run reliably in CI, containers, and Wayland/headless terminals.
* **Trade-off:** Users must install optional extras (`phala[plots]`, `phala[interactive]`, or `phala[viz]`) to use Layers 2 and 3.