# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 V SS Karthik

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, TypeAlias

import numpy as np
import numpy.typing as npt

Scalar: TypeAlias = float
StateId: TypeAlias = int
ActionId: TypeAlias = int
Seed: TypeAlias = int

ArrayF64: TypeAlias = npt.NDArray[np.float64]
ArrayI64: TypeAlias = npt.NDArray[np.int64]
ObsType: TypeAlias = int | float | ArrayF64 | dict[str, Any]
ActType: TypeAlias = int | float | ArrayF64
InfoDict: TypeAlias = dict[str, Any]

@dataclass(frozen=True, slots=True)
class StepResult:
    """Standardized environment step output."""

    observation: ObsType
    reward: Scalar
    terminated: bool
    truncated: bool
    info: InfoDict = field(default_factory=dict)

    @property
    def done(self) -> bool:
        return self.terminated or self.truncated


@dataclass(frozen=True, slots=True)
class Transition:
    """Single environment transition tuple."""

    state: ObsType
    action: ActType
    reward: Scalar
    next_state: ObsType
    terminated: bool
    truncated: bool
    info: InfoDict = field(default_factory=dict)

    @property
    def done(self) -> bool:
        return self.terminated or self.truncated
