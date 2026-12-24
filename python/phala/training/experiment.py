# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 V SS Karthik

from __future__ import annotations

import ctypes
import json
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np

import phala


def _write_readonly_cpp_view(target_view: np.ndarray, source: np.ndarray) -> None:
    """Copy `source` into the contiguous C++ buffer backing a read-only zero-copy `target_view`."""
    src = np.ascontiguousarray(source, dtype=target_view.dtype)
    if src.shape != target_view.shape:
        raise ValueError(f"Shape mismatch: expected {target_view.shape}, got {src.shape}")
    if target_view.flags.writeable:
        np.copyto(target_view, src)
        return
    ptr = int(target_view.__array_interface__["data"][0])
    nbytes = int(target_view.nbytes)
    ctypes.memmove(ptr, src.ctypes.data, nbytes)


def save_checkpoint(
    agent: Any,
    directory: str | Path,
    *,
    metadata: dict[str, Any] | None = None,
) -> Path:
    """Save agent parameters (`q_table` or `weights`, `visit_counts`, traces) and JSON metadata."""
    out_dir = Path(directory)
    out_dir.mkdir(parents=True, exist_ok=True)

    arrays: dict[str, np.ndarray] = {}
    if hasattr(agent, "q_table"):
        arrays["q_table"] = np.array(agent.q_table, copy=True)
    if hasattr(agent, "visit_counts"):
        arrays["visit_counts"] = np.array(agent.visit_counts, copy=True)
    if hasattr(agent, "q_table_a"):
        arrays["q_table_a"] = np.array(agent.q_table_a, copy=True)
    if hasattr(agent, "q_table_b"):
        arrays["q_table_b"] = np.array(agent.q_table_b, copy=True)
    if hasattr(agent, "eligibility_traces"):
        arrays["eligibility_traces"] = np.array(agent.eligibility_traces, copy=True)
    if hasattr(agent, "weights"):
        arrays["weights"] = np.array(agent.weights, copy=True)

    np.savez(out_dir / "state.npz", **arrays)

    manifest: dict[str, Any] = {
        "phala_version": getattr(phala, "__version__", "0.3.0"),
        "agent_class": type(agent).__name__,
        "num_actions": int(agent.num_actions),
        "discount_factor": float(agent.discount_factor),
        "saved_at_utc": datetime.now(timezone.utc).isoformat(),
        "metadata": metadata or {},
    }
    if hasattr(agent, "num_states"):
        manifest["num_states"] = int(agent.num_states)
    if hasattr(agent, "num_features"):
        manifest["num_features"] = int(agent.num_features)

    (out_dir / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return out_dir


def load_checkpoint(agent: Any, directory: str | Path) -> dict[str, Any]:
    """Restore zero-copy C++ buffers in `agent` from a saved checkpoint directory."""
    in_dir = Path(directory)
    manifest = json.loads((in_dir / "manifest.json").read_text(encoding="utf-8"))

    if int(manifest["num_actions"]) != agent.num_actions:
        raise ValueError(
            f"Checkpoint num_actions ({manifest['num_actions']}) does not match agent ({agent.num_actions})"
        )
    if "num_states" in manifest and hasattr(agent, "num_states"):
        if int(manifest["num_states"]) != agent.num_states:
            raise ValueError(
                f"Checkpoint num_states ({manifest['num_states']}) does not match agent ({agent.num_states})"
            )
    if "num_features" in manifest and hasattr(agent, "num_features"):
        if int(manifest["num_features"]) != agent.num_features:
            raise ValueError(
                f"Checkpoint num_features ({manifest['num_features']}) does not match agent ({agent.num_features})"
            )

    with np.load(in_dir / "state.npz") as data:
        if "q_table" in data and hasattr(agent, "q_table"):
            _write_readonly_cpp_view(agent.q_table, data["q_table"])
        if "visit_counts" in data and hasattr(agent, "visit_counts"):
            _write_readonly_cpp_view(agent.visit_counts, data["visit_counts"])
        if "q_table_a" in data and hasattr(agent, "q_table_a"):
            _write_readonly_cpp_view(agent.q_table_a, data["q_table_a"])
        if "q_table_b" in data and hasattr(agent, "q_table_b"):
            _write_readonly_cpp_view(agent.q_table_b, data["q_table_b"])
        if "eligibility_traces" in data and hasattr(agent, "eligibility_traces"):
            _write_readonly_cpp_view(agent.eligibility_traces, data["eligibility_traces"])
        if "weights" in data and hasattr(agent, "weights"):
            _write_readonly_cpp_view(agent.weights, data["weights"])

    return manifest


@dataclass
class ExperimentRun:
    """Recorded run metadata and scalar metrics for reproducible comparison."""

    name: str
    config: dict[str, Any]
    metrics: dict[str, Any] = field(default_factory=dict)
    created_at_utc: str = field(
        default_factory=lambda: datetime.now(timezone.utc).isoformat()
    )


class ExperimentTracker:
    """Lightweight JSON-backed experiment logger across algorithms and random seeds."""

    def __init__(self, root_dir: str | Path) -> None:
        self.root_dir = Path(root_dir)
        self.root_dir.mkdir(parents=True, exist_ok=True)
        self._runs: dict[str, ExperimentRun] = {}

    @property
    def runs(self) -> dict[str, ExperimentRun]:
        return dict(self._runs)

    def log_run(
        self,
        name: str,
        *,
        config: dict[str, Any],
        metrics: dict[str, Any],
        agent: Any | None = None,
    ) -> ExperimentRun:
        run = ExperimentRun(name=name, config=dict(config), metrics=dict(metrics))
        self._runs[name] = run

        run_dir = self.root_dir / name
        run_dir.mkdir(parents=True, exist_ok=True)
        payload = {
            "name": run.name,
            "phala_version": getattr(phala, "__version__", "0.3.0"),
            "created_at_utc": run.created_at_utc,
            "config": run.config,
            "metrics": run.metrics,
        }
        (run_dir / "experiment.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")

        if agent is not None:
            save_checkpoint(agent, run_dir / "checkpoint", metadata={"run_name": name})
        return run

    def compare(self, metric_key: str = "mean_return") -> list[tuple[str, float]]:
        """Rank logged runs descending by `metric_key`."""
        ranked: list[tuple[str, float]] = []
        for name, run in self._runs.items():
            if metric_key in run.metrics and run.metrics[metric_key] is not None:
                ranked.append((name, float(run.metrics[metric_key])))
        ranked.sort(key=lambda item: item[1], reverse=True)
        return ranked

