# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 V SS Karthik

from __future__ import annotations

from typing import Sequence

import numpy as np
import numpy.typing as npt

from phala import _core
from phala.core.types import ActionId, InfoDict, Scalar, StateId, StepResult
from phala.core.validation import validate_discount_factor, validate_seed
from phala.env.base import Environment
from phala.env.spaces import Discrete


class TabularMDP:
    """
    Explicit finite Markov Decision Process `(S, A, P, R, gamma)`.

    Backed by the C++20 `CppTabularMDP` with zero-copy NumPy `(S, A, S)` tensor views.
    """

    def __init__(
        self,
        num_states: int,
        num_actions: int,
        transition_probs: npt.ArrayLike,
        rewards: npt.ArrayLike,
        terminal_states: Sequence[int] | npt.ArrayLike | None = None,
        initial_dist: npt.ArrayLike | None = None,
        discount_factor: float = 0.99,
        _cpp_obj: _core.CppTabularMDP | None = None,
    ) -> None:
        if _cpp_obj is not None:
            self._cpp = _cpp_obj
            return

        validate_discount_factor(discount_factor)
        s = int(num_states)
        a = int(num_actions)

        probs_arr = np.asarray(transition_probs, dtype=np.float64)
        rewards_arr = np.asarray(rewards, dtype=np.float64)
        if probs_arr.shape != (s, a, s):
            raise ValueError(f"transition_probs must have shape ({s}, {a}, {s}), got {probs_arr.shape}")
        if rewards_arr.shape != (s, a, s):
            raise ValueError(f"rewards must have shape ({s}, {a}, {s}), got {rewards_arr.shape}")

        term_mask: list[int] = [0] * s
        if terminal_states is not None:
            arr = np.asarray(terminal_states)
            if arr.dtype == np.bool_ or (arr.shape == (s,) and set(arr.tolist()).issubset({0, 1}) and s > 2):
                # Support either boolean/binary mask of shape (S,) or list of terminal indices
                if arr.dtype == np.bool_:
                    term_mask = [1 if bool(v) else 0 for v in arr.tolist()]
                else:
                    for idx in arr.tolist():
                        term_mask[int(idx)] = 1
            else:
                for idx in arr.tolist():
                    if int(idx) < 0 or int(idx) >= s:
                        raise IndexError(f"Terminal state index {idx} out of bounds for S={s}")
                    term_mask[int(idx)] = 1

        init_list: list[float] = []
        if initial_dist is not None:
            init_arr = np.asarray(initial_dist, dtype=np.float64)
            if init_arr.shape != (s,):
                raise ValueError(f"initial_dist must have shape ({s},), got {init_arr.shape}")
            init_list = init_arr.tolist()

        self._cpp = _core.CppTabularMDP(
            s,
            a,
            probs_arr.ravel().tolist(),
            rewards_arr.ravel().tolist(),
            term_mask,
            init_list,
            float(discount_factor),
        )

    @classmethod
    def from_cpp(cls, cpp_mdp: _core.CppTabularMDP) -> TabularMDP:
        return cls(
            num_states=cpp_mdp.num_states,
            num_actions=cpp_mdp.num_actions,
            transition_probs=np.empty((0,)),
            rewards=np.empty((0,)),
            _cpp_obj=cpp_mdp,
        )

    @property
    def cpp(self) -> _core.CppTabularMDP:
        return self._cpp

    @property
    def num_states(self) -> int:
        return int(self._cpp.num_states)

    @property
    def num_actions(self) -> int:
        return int(self._cpp.num_actions)

    @property
    def discount_factor(self) -> float:
        return float(self._cpp.discount_factor)

    @property
    def P(self) -> npt.NDArray[np.float64]:
        """
        Zero-copy `(S, A, S)` transition probability tensor `P[s, a, s']`.
        """
        return np.asarray(self._cpp.probs_view())

    @property
    def R(self) -> npt.NDArray[np.float64]:
        """
        Zero-copy `(S, A, S)` transition reward tensor `R[s, a, s']`.
        """
        return np.asarray(self._cpp.rewards_view())

    @property
    def terminal_mask(self) -> npt.NDArray[np.bool_]:
        """
        Boolean mask of shape `(S,)` indicating absorbing terminal states.
        """
        return np.asarray(self._cpp.terminals_view()).astype(bool)

    @property
    def initial_dist(self) -> npt.NDArray[np.float64]:
        """
        Initial state probability vector of shape `(S,)`.
        """
        return np.asarray(self._cpp.initial_dist_view())

    def is_terminal(self, state: StateId) -> bool:
        return bool(self._cpp.is_terminal(int(state)))

    def expected_reward(self, state: StateId, action: ActionId) -> Scalar:
        return float(self._cpp.expected_reward(int(state), int(action)))

    def describe_transition(self, state: StateId, action: ActionId) -> list[dict[str, float | int]]:
        """
        Return white-box breakdown of all non-zero outgoing transitions from `(state, action)`.
        """
        branches = self._cpp.branches(int(state), int(action))
        return [
            {
                "next_state": int(b.next_state),
                "probability": float(b.probability),
                "reward": float(b.reward),
            }
            for b in branches
        ]


class MdpEnvironment(Environment):
    """
    Interactive environment simulating episodes from a `TabularMDP`.
    """

    def __init__(self, mdp: TabularMDP, max_steps: int = 1000, seed: int | None = None) -> None:
        validated_seed = validate_seed(seed, "seed")
        cpp_seed = validated_seed if validated_seed is not None else _core.CppRng.default_seed()
        self._mdp = mdp
        self._cpp = _core.CppMdpEnvironment(mdp.cpp, int(max_steps), cpp_seed)
        self._obs_space = Discrete(mdp.num_states)
        self._act_space = Discrete(mdp.num_actions)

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
        validated_seed = validate_seed(seed, "seed")
        if validated_seed is not None:
            self._cpp.seed(validated_seed)
        obs = int(self._cpp.reset())
        return obs, {"is_terminal": self._mdp.is_terminal(obs)}

    def step(self, action: ActionId) -> StepResult:
        if not self._act_space.contains(action):
            raise ValueError(f"Action {action!r} is outside action space {self._act_space}")
        out = self._cpp.step(int(action))
        return StepResult(
            observation=int(out.next_state),
            reward=float(out.reward),
            terminated=bool(out.flags.terminated),
            truncated=bool(out.flags.truncated),
            info={"elapsed_steps": int(self._cpp.elapsed_steps)},
        )
