# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 V SS Karthik

from __future__ import annotations

from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np
import numpy.typing as npt


def _import_matplotlib() -> Any:
    try:
        import matplotlib

        matplotlib.use("Agg", force=True)
        import matplotlib.pyplot as plt

        return plt
    except ImportError as exc:
        raise ImportError(
            "Static plotting requires matplotlib. Install with: pip install 'phala[plots]'"
        ) from exc


def _rolling_mean_std(
    runs: npt.NDArray[np.float64],
    window: int,
) -> tuple[npt.NDArray[np.float64], npt.NDArray[np.float64]]:
    num_runs, num_eps = runs.shape
    w = max(1, min(window, num_eps))
    smoothed = np.empty_like(runs)
    for r in range(num_runs):
        kernel = np.ones(w, dtype=np.float64) / w
        padded = np.pad(runs[r], (w - 1, 0), mode="edge")
        smoothed[r] = np.convolve(padded, kernel, mode="valid")
    return np.mean(smoothed, axis=0), np.std(smoothed, axis=0)


def plot_learning_curves(
    series: Mapping[str, Sequence[npt.ArrayLike] | npt.ArrayLike],
    *,
    window: int = 20,
    title: str = "Training Learning Curves",
    xlabel: str = "Episode",
    ylabel: str = "Episode Return",
    save_path: str | Path | None = None,
) -> Any:
    """Plot smoothed learning curves with +/-1 std bands via headless Matplotlib (`Agg`)."""
    plt = _import_matplotlib()
    fig, ax = plt.subplots(figsize=(8.5, 4.8), dpi=140)

    for label, raw in series.items():
        arr = np.asarray(raw, dtype=np.float64)
        if arr.ndim == 1:
            arr = arr[np.newaxis, :]
        elif arr.ndim != 2:
            raise ValueError(f"Expected 1D or 2D array for '{label}', got shape {arr.shape}")

        mean_curve, std_curve = _rolling_mean_std(arr, window=window)
        episodes = np.arange(1, len(mean_curve) + 1)
        (line,) = ax.plot(episodes, mean_curve, linewidth=2.0, label=label)
        if arr.shape[0] > 1:
            ax.fill_between(
                episodes,
                mean_curve - std_curve,
                mean_curve + std_curve,
                color=line.get_color(),
                alpha=0.18,
            )

    ax.set_title(title)
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    ax.grid(True, linestyle="--", alpha=0.35)
    ax.legend(frameon=False)
    fig.tight_layout()

    if save_path is not None:
        out = Path(save_path)
        out.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(out)

    return fig
