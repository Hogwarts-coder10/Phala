# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 V SS Karthik

from __future__ import annotations

from typing import Sequence

from phala import _core
from phala.core.types import ActionId, InfoDict, Scalar, StateId, StepResult
from phala.core.validation import validate_seed
from phala.env.base import Environment
from phala.env.mdp import TabularMDP
from phala.env.spaces import Discrete


def _resolve_seed(seed: int | None) -> int:
    validated = validate_seed(seed, "seed")
    return validated if validated is not None else _core.CppRng.default_seed()


class MultiArmedBandit(Environment):
    """
    Stationary K-armed Gaussian bandit benchmark.
    """

    def __init__(
        self,
        arm_means: Sequence[float],
        reward_stddev: float = 1.0,
        seed: int | None = None,
    ) -> None:
        self._cpp = _core.CppMultiArmedBandit(
            [float(m) for m in arm_means],
            float(reward_stddev),
            _resolve_seed(seed),
        )
        self._obs_space = Discrete(1)
        self._act_space = Discrete(self._cpp.num_actions)

    @property
    def observation_space(self) -> Discrete:
        return self._obs_space

    @property
    def action_space(self) -> Discrete:
        return self._act_space

    @property
    def arm_means(self) -> list[float]:
        return list(self._cpp.arm_means)

    @property
    def optimal_action(self) -> ActionId:
        return int(self._cpp.optimal_action)

    @property
    def optimal_value(self) -> Scalar:
        return float(self._cpp.optimal_value)

    def reset(self, seed: int | None = None) -> tuple[StateId, InfoDict]:
        validated = validate_seed(seed, "seed")
        if validated is not None:
            self._cpp.seed(validated)
        return int(self._cpp.reset()), {}

    def step(self, action: ActionId) -> StepResult:
        if not self._act_space.contains(action):
            raise ValueError(f"Action {action!r} is outside action space {self._act_space}")
        out = self._cpp.step(int(action))
        return StepResult(
            observation=int(out.next_state),
            reward=float(out.reward),
            terminated=bool(out.flags.terminated),
            truncated=bool(out.flags.truncated),
            info={"optimal_action": self.optimal_action},
        )


class GridWorld(Environment):
    """
    Configurable 2D GridWorld with obstacles, pits, goal, and optional slip noise.
    """

    def __init__(
        self,
        rows: int = 4,
        cols: int = 4,
        start: tuple[int, int] = (0, 0),
        goal: tuple[int, int] = (3, 3),
        obstacles: Sequence[tuple[int, int]] = (),
        pits: Sequence[tuple[int, int]] = (),
        step_reward: float = -0.04,
        goal_reward: float = 1.0,
        pit_reward: float = -1.0,
        slip_prob: float = 0.0,
        max_steps: int = 200,
        seed: int | None = None,
    ) -> None:
        self._cpp = _core.CppGridWorld(
            int(rows),
            int(cols),
            (int(start[0]), int(start[1])),
            (int(goal[0]), int(goal[1])),
            [(int(r), int(c)) for r, c in obstacles],
            [(int(r), int(c)) for r, c in pits],
            float(step_reward),
            float(goal_reward),
            float(pit_reward),
            float(slip_prob),
            int(max_steps),
            _resolve_seed(seed),
        )
        self._mdp = TabularMDP.from_cpp(self._cpp.mdp)
        self._obs_space = Discrete(self._cpp.num_states)
        self._act_space = Discrete(4)

    @property
    def mdp(self) -> TabularMDP:
        return self._mdp

    @property
    def observation_space(self) -> Discrete:
        return self._obs_space

    @property
    def action_space(self) -> Discrete:
        return self._act_space

    @property
    def rows(self) -> int:
        return int(self._cpp.rows)

    @property
    def cols(self) -> int:
        return int(self._cpp.cols)

    def coord_to_state(self, row: int, col: int) -> StateId:
        return int(self._cpp.coord_to_state(int(row), int(col)))

    def state_to_coord(self, state: StateId) -> tuple[int, int]:
        r, c = self._cpp.state_to_coord(int(state))
        return int(r), int(c)

    def reset(self, seed: int | None = None) -> tuple[StateId, InfoDict]:
        validated = validate_seed(seed, "seed")
        if validated is not None:
            self._cpp.seed(validated)
        obs = int(self._cpp.reset())
        return obs, {"coord": self.state_to_coord(obs)}

    def step(self, action: ActionId) -> StepResult:
        if not self._act_space.contains(action):
            raise ValueError(f"Action {action!r} is outside action space {self._act_space}")
        out = self._cpp.step(int(action))
        obs = int(out.next_state)
        return StepResult(
            observation=obs,
            reward=float(out.reward),
            terminated=bool(out.flags.terminated),
            truncated=bool(out.flags.truncated),
            info={"coord": self.state_to_coord(obs)},
        )


class FrozenLake(Environment):
    """
    Standard 4x4 or 8x8 FrozenLake grid benchmark (slippery or deterministic).
    """

    def __init__(
        self,
        is_slippery: bool = True,
        map_size: int = 4,
        max_steps: int = 100,
        seed: int | None = None,
    ) -> None:
        self._cpp = _core.CppFrozenLake(
            bool(is_slippery),
            int(map_size),
            int(max_steps),
            _resolve_seed(seed),
        )
        self._mdp = TabularMDP.from_cpp(self._cpp.mdp)
        self._obs_space = Discrete(self._cpp.num_states)
        self._act_space = Discrete(4)

    @property
    def mdp(self) -> TabularMDP:
        return self._mdp

    @property
    def observation_space(self) -> Discrete:
        return self._obs_space

    @property
    def action_space(self) -> Discrete:
        return self._act_space

    @property
    def is_slippery(self) -> bool:
        return bool(self._cpp.is_slippery)

    def reset(self, seed: int | None = None) -> tuple[StateId, InfoDict]:
        validated = validate_seed(seed, "seed")
        if validated is not None:
            self._cpp.seed(validated)
        obs = int(self._cpp.reset())
        return obs, {}

    def step(self, action: ActionId) -> StepResult:
        if not self._act_space.contains(action):
            raise ValueError(f"Action {action!r} is outside action space {self._act_space}")
        out = self._cpp.step(int(action))
        return StepResult(
            observation=int(out.next_state),
            reward=float(out.reward),
            terminated=bool(out.flags.terminated),
            truncated=bool(out.flags.truncated),
            info={},
        )


class CliffWalking(Environment):
    """
    4x12 Sutton & Barto CliffWalking benchmark.
    """

    def __init__(self, max_steps: int = 500, seed: int | None = None) -> None:
        self._cpp = _core.CppCliffWalking(int(max_steps), _resolve_seed(seed))
        self._mdp = TabularMDP.from_cpp(self._cpp.mdp)
        self._obs_space = Discrete(48)
        self._act_space = Discrete(4)

    @property
    def mdp(self) -> TabularMDP:
        return self._mdp

    @property
    def observation_space(self) -> Discrete:
        return self._obs_space

    @property
    def action_space(self) -> Discrete:
        return self._act_space

    def reset(self, seed: int | None = None) -> tuple[StateId, InfoDict]:
        validated = validate_seed(seed, "seed")
        if validated is not None:
            self._cpp.seed(validated)
        obs = int(self._cpp.reset())
        return obs, {}

    def step(self, action: ActionId) -> StepResult:
        if not self._act_space.contains(action):
            raise ValueError(f"Action {action!r} is outside action space {self._act_space}")
        out = self._cpp.step(int(action))
        return StepResult(
            observation=int(out.next_state),
            reward=float(out.reward),
            terminated=bool(out.flags.terminated),
            truncated=bool(out.flags.truncated),
            info={},
        )
