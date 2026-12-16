# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 V SS Karthik

from __future__ import annotations

from collections.abc import Iterable

import numpy as np
import numpy.typing as npt

_DEFAULT_ARROWS = {0: "↑", 1: "→", 2: "↓", 3: "←"}


def format_value_grid(
    values: npt.ArrayLike,
    rows: int,
    cols: int,
    *,
    precision: int = 2,
) -> str:
    """Render a 1D or `(rows, cols)` state-value array as an aligned plain-text table."""
    grid = np.asarray(values, dtype=np.float64).reshape(rows, cols)
    width = max(7, precision + 5)
    lines: list[str] = []
    for r in range(rows):
        row_cells = [f"{grid[r, c]:>{width}.{precision}f}" for c in range(cols)]
        lines.append(" | ".join(row_cells))
    return "\n".join(lines)


def format_policy_grid(
    q_table: npt.ArrayLike,
    rows: int,
    cols: int,
    *,
    obstacles: Iterable[tuple[int, int]] = (),
    goal: tuple[int, int] | None = None,
    action_arrows: dict[int, str] | None = None,
) -> str:
    """Render greedy policy arrows on a 2D GridWorld without external plotting dependencies."""
    q = np.asarray(q_table, dtype=np.float64)
    if q.shape[0] != rows * cols:
        raise ValueError(f"Expected {rows * cols} states in q_table, got {q.shape[0]}")

    arrows = action_arrows or _DEFAULT_ARROWS
    obstacle_set = set(obstacles)
    greedy = np.argmax(q, axis=1).reshape(rows, cols)

    lines: list[str] = []
    for r in range(rows):
        cells: list[str] = []
        for c in range(cols):
            if (r, c) in obstacle_set:
                cells.append("#")
            elif goal is not None and (r, c) == goal:
                cells.append("G")
            else:
                act = int(greedy[r, c])
                cells.append(arrows.get(act, str(act)))
        lines.append(" ".join(cells))
    return "\n".join(lines)
