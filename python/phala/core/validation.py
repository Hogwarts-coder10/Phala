# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 V SS Karthik


from __future__ import annotations

import math
from typing import Sequence

import numpy as np
import numpy.typing as npt

_MAX_U64 = (1 << 64) - 1


def validate_seed(seed: int | None, name: str = "seed") -> int | None:
    """Validate an unsigned 64-bit integer seed (rejecting booleans)."""
    if seed is None:
        return None
    if isinstance(seed, bool) or not isinstance(seed, (int, np.integer)):
        raise TypeError(f"{name} must be an integer or None, got {type(seed).__name__}")
    val = int(seed)
    if val < 0 or val > _MAX_U64:
        raise ValueError(f"{name} must be in [0, 2^64 - 1], got {val}")
    return val


def validate_finite(value: float, name: str = "value") -> float:
    """Ensure a scalar value is finite (not NaN or Inf)."""
    if isinstance(value, bool) or not isinstance(value, (int, float, np.number)):
        raise TypeError(f"{name} must be a real number, got {type(value).__name__}")
    val = float(value)
    if not math.isfinite(val):
        raise ValueError(f"{name} must be finite (got {val})")
    return val


def validate_in_range(
    value: float,
    low: float,
    high: float,
    name: str = "value",
) -> float:
    """Ensure a finite scalar lies within [low, high]."""
    val = validate_finite(value, name)
    if val < low or val > high:
        raise ValueError(f"{name} must be in [{low}, {high}], got {val}")
    return val


def validate_probability(p: float, name: str = "probability") -> float:
    """Ensure a probability lies in [0.0, 1.0]."""
    return validate_in_range(p, 0.0, 1.0, name)


def validate_discount_factor(gamma: float) -> float:
    """Ensure discount factor gamma lies in [0.0, 1.0]."""
    return validate_in_range(gamma, 0.0, 1.0, "discount_factor")


def validate_probability_distribution(
    probs: Sequence[float] | npt.NDArray[np.floating],
    tol: float = 1e-8,
    name: str = "probabilities",
) -> npt.NDArray[np.float64]:
    """Validate a 1D probability vector summing to 1.0."""
    arr = np.asarray(probs, dtype=np.float64)
    if arr.ndim != 1 or arr.size == 0:
        raise ValueError(f"{name} must be a non-empty 1D sequence")
    if not np.all(np.isfinite(arr)):
        raise ValueError(f"{name} must contain only finite values")
    if np.any((arr < 0.0) | (arr > 1.0)):
        raise ValueError(f"{name} entries must lie in [0.0, 1.0]")
    total = float(np.sum(arr))
    if abs(total - 1.0) > tol:
        raise ValueError(f"{name} must sum to 1.0 (got {total})")
    return arr


def validate_shape(
    array: npt.NDArray[np.generic],
    expected_shape: tuple[int | None, ...],
    name: str = "array",
) -> npt.NDArray[np.generic]:
    """Validate array rank and dimensions (None entries act as wildcards)."""
    arr = np.asarray(array)
    if arr.ndim != len(expected_shape):
        raise ValueError(
            f"{name} expected rank {len(expected_shape)}, got shape {arr.shape}"
        )
    for axis, (actual, expected) in enumerate(zip(arr.shape, expected_shape)):
        if expected is not None and actual != expected:
            raise ValueError(
                f"{name} mismatch at axis {axis}: expected {expected}, got {actual}"
            )
    return arr
