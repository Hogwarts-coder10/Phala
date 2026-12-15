# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 V SS Karthik

from __future__ import annotations

from typing import Literal

import numpy as np
import numpy.typing as npt

from phala import _core
from phala.agents.base import (
    BaseTabularAgent,
    EpsilonSchedule,
    resolve_agent_seed,
    resolve_cpp_policy,
)
from phala.agents.tabular import _resolve_schedule
from phala.env.base import Environment
from phala.policies.base import BasePolicy

TraceModeLiteral = Literal["accumulating", "replacing"]


def _resolve_trace_mode(mode: TraceModeLiteral) -> _core.CppTraceMode:
    if mode == "accumulating":
        return _core.CppTraceMode.Accumulating
    if mode == "replacing":
        return _core.CppTraceMode.Replacing
    raise ValueError(f"trace_mode must be 'accumulating' or 'replacing', got {mode!r}")


class SARSALambda(BaseTabularAgent):
    """On-policy backward-view SARSA(lambda) agent with accumulating or replacing eligibility traces."""

    def __init__(
        self,
        num_states: int,
        num_actions: int,
        learning_rate: float = 0.1,
        discount_factor: float = 0.99,
        lambda_: float = 0.8,
        trace_mode: TraceModeLiteral = "accumulating",
        schedule: EpsilonSchedule | None = None,
        seed: int | None = None,
        policy: BasePolicy | None = None,
    ) -> None:
        self._behavior_policy = policy
        self._cpp = _core.CppSarsaLambdaAgent(
            int(num_states),
            int(num_actions),
            float(learning_rate),
            float(discount_factor),
            float(lambda_),
            _resolve_trace_mode(trace_mode),
            _resolve_schedule(schedule),
            resolve_agent_seed(seed),
            resolve_cpp_policy(policy),
        )

    @property
    def learning_rate(self) -> float:
        return float(self._cpp.learning_rate)

    @property
    def lambda_(self) -> float:
        return float(self._cpp.lambda_)

    @property
    def trace_mode(self) -> TraceModeLiteral:
        return (
            "replacing"
            if self._cpp.trace_mode == _core.CppTraceMode.Replacing
            else "accumulating"
        )

    @property
    def eligibility_traces(self) -> npt.NDArray[np.float64]:
        """Zero-copy `(S, A)` eligibility trace matrix `E(s, a)`."""
        return np.asarray(self._cpp.eligibility_traces_view())

    @property
    def active_trace_count(self) -> int:
        return int(self._cpp.active_trace_count)

    def reset_traces(self) -> None:
        self._cpp.reset_traces()

    def _fit_python_env(
        self,
        env: Environment,
        episodes: int,
        max_steps_per_episode: int,
    ) -> None:
        for ep in range(episodes):
            self._advance_python_episode_policy(ep)
            self._cpp.reset_traces()
            s, _ = env.reset()
            a = int(self._cpp.select_policy_action(int(s)))
            for step in range(max_steps_per_episode):
                res = env.step(a)
                truncated = bool(res.truncated) or (
                    (step + 1 >= max_steps_per_episode) and not res.terminated
                )
                a_next = int(self._cpp.select_policy_action(int(res.observation)))
                flags = _core.StepFlags(bool(res.terminated), truncated)
                self._cpp.update_step(
                    int(s), a, float(res.reward), int(res.observation), a_next, flags
                )
                s = res.observation
                a = a_next
                if res.terminated or truncated:
                    break


class WatkinsQLambda(BaseTabularAgent):
    """Off-policy Watkins's Q(lambda) agent that zeroes eligibility traces on exploratory actions."""

    def __init__(
        self,
        num_states: int,
        num_actions: int,
        learning_rate: float = 0.1,
        discount_factor: float = 0.99,
        lambda_: float = 0.8,
        trace_mode: TraceModeLiteral = "accumulating",
        schedule: EpsilonSchedule | None = None,
        seed: int | None = None,
        policy: BasePolicy | None = None,
    ) -> None:
        self._behavior_policy = policy
        self._cpp = _core.CppWatkinsQLambdaAgent(
            int(num_states),
            int(num_actions),
            float(learning_rate),
            float(discount_factor),
            float(lambda_),
            _resolve_trace_mode(trace_mode),
            _resolve_schedule(schedule),
            resolve_agent_seed(seed),
            resolve_cpp_policy(policy),
        )

    @property
    def learning_rate(self) -> float:
        return float(self._cpp.learning_rate)

    @property
    def lambda_(self) -> float:
        return float(self._cpp.lambda_)

    @property
    def trace_mode(self) -> TraceModeLiteral:
        return (
            "replacing"
            if self._cpp.trace_mode == _core.CppTraceMode.Replacing
            else "accumulating"
        )

    @property
    def eligibility_traces(self) -> npt.NDArray[np.float64]:
        """Zero-copy `(S, A)` eligibility trace matrix `E(s, a)`."""
        return np.asarray(self._cpp.eligibility_traces_view())

    @property
    def active_trace_count(self) -> int:
        return int(self._cpp.active_trace_count)

    def reset_traces(self) -> None:
        self._cpp.reset_traces()

    def _fit_python_env(
        self,
        env: Environment,
        episodes: int,
        max_steps_per_episode: int,
    ) -> None:
        for ep in range(episodes):
            self._advance_python_episode_policy(ep)
            self._cpp.reset_traces()
            s, _ = env.reset()
            a = int(self._cpp.select_policy_action(int(s)))
            for step in range(max_steps_per_episode):
                res = env.step(a)
                truncated = bool(res.truncated) or (
                    (step + 1 >= max_steps_per_episode) and not res.terminated
                )
                a_next = int(self._cpp.select_policy_action(int(res.observation)))
                flags = _core.StepFlags(bool(res.terminated), truncated)
                self._cpp.update_step(
                    int(s), a, float(res.reward), int(res.observation), a_next, flags
                )
                s = res.observation
                a = a_next
                if res.terminated or truncated:
                    break
