# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 V SS Karthik

from __future__ import annotations

from collections.abc import Iterable
from pathlib import Path
from typing import Any

import numpy as np
import numpy.typing as npt

_DEFAULT_ARROWS = {0: "↑", 1: "→", 2: "↓", 3: "←"}


def _import_plotly() -> Any:
    try:
        import plotly.graph_objects as go

        return go
    except ImportError as exc:
        raise ImportError(
            "Interactive inspection requires plotly. Install with: pip install 'phala[interactive]'"
        ) from exc


def plot_value_heatmap(
    values: npt.ArrayLike,
    rows: int,
    cols: int,
    *,
    title: str = "State-Value Function V(s)",
    save_html: str | Path | None = None,
    show: bool = False,
) -> Any:
    """Build an interactive Plotly state-value heatmap with hover inspection."""
    go = _import_plotly()
    grid = np.asarray(values, dtype=np.float64).reshape(rows, cols)

    hover_text = [
        [f"State ({r}, {c}) [id={r * cols + c}]<br>V(s) = {grid[r, c]:.4f}" for c in range(cols)]
        for r in range(rows)
    ]

    fig = go.Figure(
        data=go.Heatmap(
            z=grid,
            text=hover_text,
            hoverinfo="text",
            colorscale="Viridis",
            colorbar={"title": "V(s)"},
        )
    )
    fig.update_yaxes(autorange="reversed", title="Row")
    fig.update_xaxes(title="Col")
    fig.update_layout(title=title, template="plotly_dark")

    if save_html is not None:
        out = Path(save_html)
        out.parent.mkdir(parents=True, exist_ok=True)
        fig.write_html(str(out), include_plotlyjs=True)
    if show:
        fig.show()
    return fig


def plot_gridworld_policy(
    q_table: npt.ArrayLike,
    rows: int,
    cols: int,
    *,
    visit_counts: npt.ArrayLike | None = None,
    obstacles: Iterable[tuple[int, int]] = (),
    goal: tuple[int, int] | None = None,
    action_arrows: dict[int, str] | None = None,
    title: str = "Learned Policy & Q-Value Overlay",
    save_html: str | Path | None = None,
    show: bool = False,
) -> Any:
    """Build an interactive Plotly V(s) heatmap + directional policy arrows + full Q-value hover."""
    go = _import_plotly()
    q = np.asarray(q_table, dtype=np.float64)
    if q.shape[0] != rows * cols:
        raise ValueError(f"Expected {rows * cols} states in q_table, got {q.shape[0]}")

    counts = (
        np.asarray(visit_counts, dtype=np.int64)
        if visit_counts is not None
        else np.zeros_like(q, dtype=np.int64)
    )
    arrows = action_arrows or _DEFAULT_ARROWS
    obstacle_set = set(obstacles)

    v_grid = np.max(q, axis=1).reshape(rows, cols)
    greedy_grid = np.argmax(q, axis=1).reshape(rows, cols)

    cell_symbols: list[list[str]] = []
    hover_text: list[list[str]] = []

    for r in range(rows):
        row_sym: list[str] = []
        row_hover: list[str] = []
        for c in range(cols):
            sid = r * cols + c
            q_row = q[sid]
            n_row = counts[sid]
            total_n = int(np.sum(n_row))

            # Softmax-like empirical entropy proxy over Q-values for diagnostic inspection
            shifted = q_row - np.max(q_row)
            probs = np.exp(shifted) / np.sum(np.exp(shifted))
            entropy = float(-np.sum(probs * np.log(np.clip(probs, 1e-12, 1.0))))

            if (r, c) in obstacle_set:
                row_sym.append("#")
                label = "Obstacle"
            elif goal is not None and (r, c) == goal:
                row_sym.append("G")
                label = "Goal"
            else:
                act = int(greedy_grid[r, c])
                row_sym.append(arrows.get(act, str(act)))
                label = f"Greedy: {arrows.get(act, act)} (a={act})"

            q_lines = "<br>".join(
                f"  a={a} ({arrows.get(a, a)}): Q={q_row[a]:.4f}, N={int(n_row[a])}"
                for a in range(q.shape[1])
            )
            row_hover.append(
                f"<b>({r}, {c})</b> [state={sid}] — {label}<br>"
                f"V(s) = {v_grid[r, c]:.4f} | Visits = {total_n} | Entropy = {entropy:.3f}<br>"
                f"{q_lines}"
            )
        cell_symbols.append(row_sym)
        hover_text.append(row_hover)

    fig = go.Figure(
        data=go.Heatmap(
            z=v_grid,
            text=hover_text,
            hoverinfo="text",
            colorscale="Viridis",
            colorbar={"title": "V(s)"},
        )
    )

    for r in range(rows):
        for c in range(cols):
            fig.add_annotation(
                x=c,
                y=r,
                text=cell_symbols[r][c],
                showarrow=False,
                font={"size": 16, "color": "white"},
            )

    fig.update_yaxes(autorange="reversed", title="Row")
    fig.update_xaxes(title="Col")
    fig.update_layout(title=title, template="plotly_dark")

    if save_html is not None:
        out = Path(save_html)
        out.parent.mkdir(parents=True, exist_ok=True)
        fig.write_html(str(out), include_plotlyjs=True)
    if show:
        fig.show()
    return fig
