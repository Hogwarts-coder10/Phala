# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 V SS Karthik

from __future__ import annotations

import numpy as np
import numpy.typing as npt

from phala import _core
from phala.agents.base import (
    BaseTabularAgent,
    EpsilonSchedule,
    resolve_agent_seed,
    resolve_cpp_policy,
)
from phala.env.base import Environment
from phala.policies.base import BasePolicy


def _resolve_schedule(schedule: EpsilonSchedule | None) -> _core.CppEpsilonSchedule:
    return (schedule if schedule is not None else EpsilonSchedule()).to_cpp()


class MonteCarloControl(BaseTabularAgent):
    """On-policy Monte Carlo Control (First-Visit or Every-Visit)."""

    def __init__(
        self,
        num_states: int,
        num_actions: int,
        discount_factor: float = 0.99,
        first_visit: bool = True,
        step_size: float | None = None,
        schedule: EpsilonSchedule | None = None,
        seed: int | None = None,
        policy: BasePolicy | None = None,
    ) -> None:
        self._behavior_policy = policy
        alpha = -1.0 if step_size is None else float(step_size)
        self._cpp = _core.CppMonteCarloAgent(
            int(num_states),
            int(num_actions),
            float(discount_factor),
            bool(first_visit),
            alpha,
            _resolve_schedule(schedule),
            resolve_agent_seed(seed),
            resolve_cpp_policy(policy),
        )

    def _fit_python_env(
        self,
        env: Environment,
        episodes: int,
        max_steps_per_episode: int,
    ) -> None:
        for ep in range(episodes):
            self._advance_python_episode_policy(ep)
            s, _ = env.reset()
            trajectory: list[_core.DiscreteTransition] = []
            for _ in range(max_steps_per_episode):
                a = int(self._cpp.select_policy_action(int(s)))
                res = env.step(a)
                flags = _core.StepFlags(res.terminated, res.truncated)
                trajectory.append(
                    _core.DiscreteTransition(int(s), a, float(res.reward), int(res.observation), flags)
                )
                s = res.observation
                if res.done:
                    break
            self._cpp.update_episode(trajectory)


class OffPolicyMonteCarloControl(BaseTabularAgent):
    """Off-policy Monte Carlo Control via Ordinary or Weighted Importance Sampling."""

    def __init__(
        self,
        num_states: int,
        num_actions: int,
        discount_factor: float = 0.99,
        weighted: bool = True,
        schedule: EpsilonSchedule | None = None,
        seed: int | None = None,
        policy: BasePolicy | None = None,
    ) -> None:
        self._behavior_policy = policy
        self._cpp = _core.CppOffPolicyMonteCarloAgent(
            int(num_states),
            int(num_actions),
            float(discount_factor),
            bool(weighted),
            _resolve_schedule(schedule),
            resolve_agent_seed(seed),
            resolve_cpp_policy(policy),
        )

    @property
    def weighted(self) -> bool:
        """Whether weighted importance sampling (`True`) or ordinary IS (`False`) is used."""
        return bool(self._cpp.weighted)

    @property
    def cumulative_weights(self) -> npt.NDArray[np.float64]:
        """Zero-copy `(S, A)` cumulative importance weights `C(s, a)`."""
        return np.asarray(self._cpp.cumulative_weights_view())

    def _fit_python_env(
        self,
        env: Environment,
        episodes: int,
        max_steps_per_episode: int,
    ) -> None:
        for ep in range(episodes):
            self._advance_python_episode_policy(ep)
            s, _ = env.reset()
            trajectory: list[_core.DiscreteTransition] = []
            for _ in range(max_steps_per_episode):
                a = int(self._cpp.select_policy_action(int(s)))
                res = env.step(a)
                flags = _core.StepFlags(res.terminated, res.truncated)
                trajectory.append(
                    _core.DiscreteTransition(int(s), a, float(res.reward), int(res.observation), flags)
                )
                s = res.observation
                if res.done:
                    break
            self._cpp.update_episode(trajectory)


class SARSA(BaseTabularAgent):
    """On-policy TD(0) SARSA control agent."""

    def __init__(
        self,
        num_states: int,
        num_actions: int,
        learning_rate: float = 0.1,
        discount_factor: float = 0.99,
        schedule: EpsilonSchedule | None = None,
        seed: int | None = None,
        policy: BasePolicy | None = None,
    ) -> None:
        self._behavior_policy = policy
        self._cpp = _core.CppSarsaAgent(
            int(num_states),
            int(num_actions),
            float(learning_rate),
            float(discount_factor),
            _resolve_schedule(schedule),
            resolve_agent_seed(seed),
            resolve_cpp_policy(policy),
        )

    def _fit_python_env(
        self,
        env: Environment,
        episodes: int,
        max_steps_per_episode: int,
    ) -> None:
        for ep in range(episodes):
            self._advance_python_episode_policy(ep)
            s, _ = env.reset()
            a = int(self._cpp.select_policy_action(int(s)))
            for _ in range(max_steps_per_episode):
                res = env.step(a)
                a_next = int(self._cpp.select_policy_action(int(res.observation)))
                flags = _core.StepFlags(res.terminated, res.truncated)
                self._cpp.update_step(int(s), a, float(res.reward), int(res.observation), a_next, flags)
                s = res.observation
                a = a_next
                if res.done:
                    break


class QLearning(BaseTabularAgent):
    """Off-policy TD(0) Q-Learning control agent."""

    def __init__(
        self,
        num_states: int,
        num_actions: int,
        learning_rate: float = 0.1,
        discount_factor: float = 0.99,
        schedule: EpsilonSchedule | None = None,
        seed: int | None = None,
        policy: BasePolicy | None = None,
    ) -> None:
        self._behavior_policy = policy
        self._cpp = _core.CppQLearningAgent(
            int(num_states),
            int(num_actions),
            float(learning_rate),
            float(discount_factor),
            _resolve_schedule(schedule),
            resolve_agent_seed(seed),
            resolve_cpp_policy(policy),
        )

    def _fit_python_env(
        self,
        env: Environment,
        episodes: int,
        max_steps_per_episode: int,
    ) -> None:
        for ep in range(episodes):
            self._advance_python_episode_policy(ep)
            s, _ = env.reset()
            for _ in range(max_steps_per_episode):
                a = int(self._cpp.select_policy_action(int(s)))
                res = env.step(a)
                flags = _core.StepFlags(res.terminated, res.truncated)
                self._cpp.update_step(int(s), a, float(res.reward), int(res.observation), flags)
                s = res.observation
                if res.done:
                    break


class ExpectedSARSA(BaseTabularAgent):
    """TD(0) Expected SARSA control agent."""

    def __init__(
        self,
        num_states: int,
        num_actions: int,
        learning_rate: float = 0.1,
        discount_factor: float = 0.99,
        schedule: EpsilonSchedule | None = None,
        seed: int | None = None,
        policy: BasePolicy | None = None,
    ) -> None:
        self._behavior_policy = policy
        self._cpp = _core.CppExpectedSarsaAgent(
            int(num_states),
            int(num_actions),
            float(learning_rate),
            float(discount_factor),
            _resolve_schedule(schedule),
            resolve_agent_seed(seed),
            resolve_cpp_policy(policy),
        )

    def _fit_python_env(
        self,
        env: Environment,
        episodes: int,
        max_steps_per_episode: int,
    ) -> None:
        for ep in range(episodes):
            self._advance_python_episode_policy(ep)
            s, _ = env.reset()
            for _ in range(max_steps_per_episode):
                a = int(self._cpp.select_policy_action(int(s)))
                res = env.step(a)
                flags = _core.StepFlags(res.terminated, res.truncated)
                self._cpp.update_step(int(s), a, float(res.reward), int(res.observation), flags)
                s = res.observation
                if res.done:
                    break


class DoubleQLearning(BaseTabularAgent):
    """Double Q-Learning agent maintaining dual `Q_A` and `Q_B` tables to prevent maximization bias."""

    def __init__(
        self,
        num_states: int,
        num_actions: int,
        learning_rate: float = 0.1,
        discount_factor: float = 0.99,
        schedule: EpsilonSchedule | None = None,
        seed: int | None = None,
        policy: BasePolicy | None = None,
    ) -> None:
        self._behavior_policy = policy
        self._cpp = _core.CppDoubleQLearningAgent(
            int(num_states),
            int(num_actions),
            float(learning_rate),
            float(discount_factor),
            _resolve_schedule(schedule),
            resolve_agent_seed(seed),
            resolve_cpp_policy(policy),
        )

    @property
    def q_table_a(self) -> npt.NDArray[np.float64]:
        """Zero-copy `(S, A)` primary action-value table `Q_A(s, a)`."""
        return np.asarray(self._cpp.q_table_a_view())

    @property
    def q_table_b(self) -> npt.NDArray[np.float64]:
        """Zero-copy `(S, A)` secondary action-value table `Q_B(s, a)`."""
        return np.asarray(self._cpp.q_table_b_view())

    def _fit_python_env(
        self,
        env: Environment,
        episodes: int,
        max_steps_per_episode: int,
    ) -> None:
        for ep in range(episodes):
            self._advance_python_episode_policy(ep)
            s, _ = env.reset()
            for _ in range(max_steps_per_episode):
                a = int(self._cpp.select_policy_action(int(s)))
                res = env.step(a)
                flags = _core.StepFlags(res.terminated, res.truncated)
                self._cpp.update_step(int(s), a, float(res.reward), int(res.observation), flags)
                s = res.observation
                if res.done:
                    break

