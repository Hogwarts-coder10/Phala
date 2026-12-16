# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 V SS Karthik

from __future__ import annotations

import numpy as np
import numpy.typing as npt

from phala import _core
from phala.core.types import ActionId, InfoDict, StepResult
from phala.core.validation import validate_seed
from phala.env.base import Environment
from phala.env.spaces import Box, Discrete


def _resolve_seed(seed: int | None) -> int:
    validated = validate_seed(seed, "seed")
    return validated if validated is not None else _core.CppRng.default_seed()


class CartPole(Environment):
    """Barto, Sutton & Anderson (1983) continuous CartPole-v1 environment."""

    def __init__(self, max_steps: int = 500, seed: int | None = None) -> None:
        self._cpp = _core.CppCartPole(int(max_steps), _resolve_seed(seed))
        self._obs_space = Box(
            low=np.asarray(self._cpp.low, dtype=np.float64),
            high=np.asarray(self._cpp.high, dtype=np.float64),
        )
        self._act_space = Discrete(2)

    @property
    def observation_space(self) -> Box:
        return self._obs_space

    @property
    def action_space(self) -> Discrete:
        return self._act_space

    def reset(self, seed: int | None = None) -> tuple[npt.NDArray[np.float64], InfoDict]:
        validated = validate_seed(seed, "seed")
        if validated is not None:
            self._cpp.seed(validated)
        obs = np.asarray(self._cpp.reset(), dtype=np.float64)
        return obs, {}

    def step(self, action: ActionId) -> StepResult:
        if not self._act_space.contains(action):
            raise ValueError(f"Action {action!r} is outside action space {self._act_space}")
        out = self._cpp.step(int(action))
        return StepResult(
            observation=np.asarray(out.next_observation, dtype=np.float64),
            reward=float(out.reward),
            terminated=bool(out.flags.terminated),
            truncated=bool(out.flags.truncated),
            info={},
        )


class MountainCar(Environment):
    """Moore (1990) continuous MountainCar-v0 control benchmark."""

    def __init__(self, max_steps: int = 200, seed: int | None = None) -> None:
        self._cpp = _core.CppMountainCar(int(max_steps), _resolve_seed(seed))
        self._obs_space = Box(
            low=np.asarray(self._cpp.low, dtype=np.float64),
            high=np.asarray(self._cpp.high, dtype=np.float64),
        )
        self._act_space = Discrete(3)

    @property
    def observation_space(self) -> Box:
        return self._obs_space

    @property
    def action_space(self) -> Discrete:
        return self._act_space

    def reset(self, seed: int | None = None) -> tuple[npt.NDArray[np.float64], InfoDict]:
        validated = validate_seed(seed, "seed")
        if validated is not None:
            self._cpp.seed(validated)
        obs = np.asarray(self._cpp.reset(), dtype=np.float64)
        return obs, {}

    def step(self, action: ActionId) -> StepResult:
        if not self._act_space.contains(action):
            raise ValueError(f"Action {action!r} is outside action space {self._act_space}")
        out = self._cpp.step(int(action))
        return StepResult(
            observation=np.asarray(out.next_observation, dtype=np.float64),
            reward=float(out.reward),
            terminated=bool(out.flags.terminated),
            truncated=bool(out.flags.truncated),
            info={},
        )

