# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 V SS Karthik

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any, Sequence

import numpy as np
import numpy.typing as npt

class Space(ABC):
    """
    Abstract base class for observation and action spaces.
    """

    @abstractmethod
    def contains(self,x: Any) -> bool:
        """
        Returns true if `x` is a vaild member of this space.
        """

    @abstractmethod
    def sample(self,rng: np.random.Generator | None = None) -> Any:
        """
        Sample a uniform random element from this space.
        """


class Discrete(Space):
    """
    Finite Discrete space `{0, 1, 2, 3, 4,....., n - 1}
    """

    def __init__(self, n: int) -> None:
        if isinstance(n, bool) or not isinstance(n, (int, np.integer)) or int(n) <= 0:
            raise ValueError(f"Discrete space size n must be a positive integer, got {n!r}")
        self.n: int = int(n)

    def contains(self, x: Any) -> bool:
        if isinstance(x, bool) or not isinstance(x, (int, np.integer)):
            return False
        val = int(x)
        return 0 <= val < self.n

    def sample(self, rng: np.random.Generator | None = None) -> int:
        gen = rng if rng is not None else np.random.default_rng()
        return int(gen.integers(0, self.n))

    def __eq__(self, other: object) -> bool:
        return isinstance(other, Discrete) and self.n == other.n

    def __repr__(self) -> str:
        return f"Discrete({self.n})"

class Box(Space):
    """Bounded continuous box space in R^d."""

    def __init__(
        self,
        low: Sequence[float] | npt.NDArray[np.floating] | float,
        high: Sequence[float] | npt.NDArray[np.floating] | float,
        shape: tuple[int, ...] | None = None,
    ) -> None:
        low_arr = np.asarray(low, dtype=np.float64)
        high_arr = np.asarray(high, dtype=np.float64)

        if shape is not None:
            if len(shape) == 0 or any(d <= 0 for d in shape):
                raise ValueError(f"Box shape dimensions must be positive, got {shape}")
            low_arr = np.broadcast_to(low_arr, shape).astype(np.float64, copy=True)
            high_arr = np.broadcast_to(high_arr, shape).astype(np.float64, copy=True)
        else:
            if low_arr.ndim == 0 or high_arr.ndim == 0:
                raise ValueError("Provide `shape` when `low` or `high` is a scalar")
            if low_arr.shape != high_arr.shape:
                raise ValueError(f"Box low shape {low_arr.shape} != high shape {high_arr.shape}")

        if not (np.all(np.isfinite(low_arr)) and np.all(np.isfinite(high_arr))):
            raise ValueError("Box bounds must be finite")
        if np.any(low_arr > high_arr):
            raise ValueError("Box requires low <= high elementwise")

        self.low: npt.NDArray[np.float64] = low_arr
        self.high: npt.NDArray[np.float64] = high_arr
        self.shape: tuple[int, ...] = tuple(low_arr.shape)

    def contains(self, x: Any) -> bool:
        arr = np.asarray(x, dtype=np.float64)
        if arr.shape != self.shape or not np.all(np.isfinite(arr)):
            return False
        return bool(np.all((arr >= self.low) & (arr <= self.high)))

    def sample(self, rng: np.random.Generator | None = None) -> npt.NDArray[np.float64]:
        gen = rng if rng is not None else np.random.default_rng()
        return gen.uniform(self.low, self.high).astype(np.float64)

    def __eq__(self, other: object) -> bool:
        return (
            isinstance(other, Box)
            and self.shape == other.shape
            and np.array_equal(self.low, other.low)
            and np.array_equal(self.high, other.high)
        )

    def __repr__(self) -> str:
        return f"Box(shape={self.shape})"
