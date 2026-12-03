# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 V SS Karthik

from __future__ import annotations

from abc import ABC, abstractmethod

from phala.core.types import ActType, InfoDict, ObsType, StepResult
from phala.env.spaces import Space


class Environment(ABC):
    """
    Standardized interactive RL environment interface.
    """

    @property
    @abstractmethod
    def observation_space(self) -> Space:
        """
        Observation space of the environment.
        """

    @property
    @abstractmethod
    def action_space(self) -> Space:
        """
        Action space of the environment.
        """

    @abstractmethod
    def reset(self, seed: int | None = None) -> tuple[ObsType, InfoDict]:
        """
        Reset environment state and return `(initial_observation, info)`.
        """

    @abstractmethod
    def step(self, action: ActType) -> StepResult:
        """
        Execute `action` for one timestep and return a `StepResult`.
        """
