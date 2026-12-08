# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 V SS Karthik

from __future__ import annotations

from typing import Any

import numpy as np
import numpy.typing as npt

from phala import _core
from phala.agents.base import (
    BaseTabularAgent,
    EpsilonSchedule,
    format_tabular_explanation,
    resolve_agent_seed,
)
from phala.agents.tabular import _resolve_schedule
from phala.core.types import StateId
from phala.env.base import Environment


class NStepSARSA(BaseTabularAgent):
    """
    On-policy multi-step n-step SARSA control agent.
    """

    def __init__(
        self,
        num_states: int,
        num_actions: int,
        n_steps: int = 4,
        learning_rate: float = 0.1,
        discount_factor: float = 0.99,
        schedule: EpsilonSchedule | None = None,
        seed: int | None = None,
    ) -> None:
        self._cpp = _core.CppNStepSarsaAgent(
            int(num_states),
            int(num_actions),
            int(n_steps),
            float(learning_rate),
            float(discount_factor),
            _resolve_schedule(schedule),
            resolve_agent_seed(seed),
        )

    @property
    def n_steps(self) -> int:
        return int(self._cpp.n_steps)

    def _fit_python_env(
        self,
        env: Environment,
        episodes: int,
        max_steps_per_episode: int,
    ) -> None:
        sched = self._cpp.epsilon_schedule
        for ep in range(episodes):
            eps = float(sched.value_at(ep))
            s, _ = env.reset()
            a = int(self._cpp.select_action(int(s), eps))
            trajectory: list[_core.DiscreteTransition] = []
            final_terminated = False
            final_next_state = int(s)

            for step in range(max_steps_per_episode):
                res = env.step(a)
                truncated = bool(res.truncated) or ((step + 1 >= max_steps_per_episode) and not res.terminated)
                flags = _core.StepFlags(bool(res.terminated), truncated)
                trajectory.append(
                    _core.DiscreteTransition(int(s), a, float(res.reward), int(res.observation), flags)
                )
                final_terminated = bool(res.terminated)
                final_next_state = int(res.observation)
                if res.terminated or truncated:
                    break
                s = res.observation
                a = int(self._cpp.select_action(int(s), eps))

            terminal_next_a = 0 if final_terminated else int(self._cpp.select_action(final_next_state, eps))
            self._cpp.update_episode(trajectory, terminal_next_a)


class DynaQ(BaseTabularAgent):
    """
    Tabular Dyna-Q agent combining direct Q-learning with learned-model planning sweeps.
    """

    def __init__(
        self,
        num_states: int,
        num_actions: int,
        planning_steps: int = 10,
        learning_rate: float = 0.1,
        discount_factor: float = 0.99,
        schedule: EpsilonSchedule | None = None,
        seed: int | None = None,
    ) -> None:
        self._cpp = _core.CppDynaQAgent(
            int(num_states),
            int(num_actions),
            int(planning_steps),
            float(learning_rate),
            float(discount_factor),
            _resolve_schedule(schedule),
            resolve_agent_seed(seed),
        )

    @property
    def planning_steps(self) -> int:
        return int(self._cpp.planning_steps)

    @property
    def observed_pair_count(self) -> int:
        return int(self._cpp.observed_pair_count)

    @property
    def learned_model(self) -> dict[str, npt.NDArray[Any]]:
        """Zero-copy `(S, A)` views of the learned world model (`known`, `next_state`, `reward`, `terminated`)."""
        return {
            "known": np.asarray(self._cpp.model_known_view(), dtype=bool),
            "next_state": np.asarray(self._cpp.model_next_state_view()),
            "reward": np.asarray(self._cpp.model_reward_view()),
            "terminated": np.asarray(self._cpp.model_terminated_view(), dtype=bool),
        }

    def explain(self, state: StateId) -> dict[str, Any]:
        """Return Q-values, advantages, visit counts, and learned world-model predictions for `state`."""
        dyna_exp = self._cpp.explain_dyna_state(int(state))
        formatted = format_tabular_explanation(dyna_exp.base)

        for action_dict, pred in zip(formatted["actions"], dyna_exp.model_predictions, strict=True):
            known = bool(pred.known)
            action_dict["learned_model"] = {
                "known": known,
                "next_state": int(pred.next_state) if known else None,
                "reward": float(pred.reward) if known else None,
                "terminated": bool(pred.terminated) if known else None,
            }

        formatted["observed_pair_count"] = self.observed_pair_count
        return formatted

    def _fit_python_env(
        self,
        env: Environment,
        episodes: int,
        max_steps_per_episode: int,
    ) -> None:
        sched = self._cpp.epsilon_schedule
        for ep in range(episodes):
            eps = float(sched.value_at(ep))
            s, _ = env.reset()
            for _ in range(max_steps_per_episode):
                a = int(self._cpp.select_action(int(s), eps))
                res = env.step(a)
                flags = _core.StepFlags(res.terminated, res.truncated)
                self._cpp.update_step(int(s), a, float(res.reward), int(res.observation), flags)
                s = res.observation
                if res.done:
                    break
