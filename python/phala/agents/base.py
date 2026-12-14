# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 V SS Karthik

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Any, Literal

import numpy as np
import numpy.typing as npt

from phala import _core
from phala.core.types import ActionId, StateId
from phala.core.validation import validate_seed
from phala.env.base import Environment
from phala.env.classic import CliffWalking, FrozenLake, GridWorld, MultiArmedBandit
from phala.env.mdp import MdpEnvironment
from phala.env.spaces import Discrete
from phala.policies.base import BasePolicy


@dataclass(frozen=True)
class EpsilonSchedule:
    """Exploration schedule configuration for epsilon-greedy tabular policies."""

    initial_epsilon: float = 1.0
    min_epsilon: float = 0.05
    decay_rate: float = 0.995
    mode: Literal["exponential", "linear"] = "exponential"
    decay_steps: int = 1000

    def to_cpp(self) -> _core.CppEpsilonSchedule:
        cpp_mode = (
            _core.CppDecayMode.Linear
            if self.mode == "linear"
            else _core.CppDecayMode.Exponential
        )
        return _core.CppEpsilonSchedule(
            float(self.initial_epsilon),
            float(self.min_epsilon),
            float(self.decay_rate),
            cpp_mode,
            int(self.decay_steps),
        )


def resolve_agent_seed(seed: int | None) -> int:
    validated = validate_seed(seed, "seed")
    return validated if validated is not None else _core.CppRng.default_seed()


def resolve_cpp_policy(policy: BasePolicy | None) -> _core.CppPolicy | None:
    if policy is None:
        return None
    if not isinstance(policy, BasePolicy):
        raise TypeError(f"Expected BasePolicy or None, got {type(policy).__name__}")
    cpp_pol = getattr(policy, "_cpp_policy", None)
    if cpp_pol is None:
        raise TypeError(f"Policy {type(policy).__name__} does not expose a C++ backend policy")
    return cpp_pol


def format_tabular_explanation(cpp_exp: _core.CppTabularStateExplanation) -> dict[str, Any]:
    """Convert a C++ `CppTabularStateExplanation` into a clean Python dictionary."""
    actions: list[dict[str, Any]] = []
    for info in cpp_exp.actions:
        actions.append(
            {
                "action": int(info.action),
                "q_value": float(info.q_value),
                "q_value_b": float(info.q_value_b),
                "advantage": float(info.advantage),
                "visit_count": int(info.visit_count),
                "policy_prob": float(info.policy_prob),
                "is_greedy": bool(info.is_greedy),
            }
        )

    return {
        "state": int(cpp_exp.state),
        "state_value": float(cpp_exp.state_value),
        "greedy_action": int(cpp_exp.greedy_action),
        "policy_entropy": float(cpp_exp.policy_entropy),
        "total_visits": int(cpp_exp.total_visits),
        "uncertainty_score": float(cpp_exp.uncertainty_score),
        "actions": actions,
        "summary": str(cpp_exp.summary),
    }


class BaseTabularAgent(ABC):
    """Abstract base class for white-box C++20-backed tabular RL agents."""

    _cpp: Any
    _behavior_policy: BasePolicy | None = None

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
    def current_epsilon(self) -> float:
        return float(self._cpp.current_epsilon)

    @property
    def behavior_policy(self) -> BasePolicy | None:
        """Optional explicit exploration policy attached to this agent."""
        return self._behavior_policy

    @property
    def q_table(self) -> npt.NDArray[np.float64]:
        """Zero-copy `(S, A)` action-value table `Q(s, a)`."""
        return np.asarray(self._cpp.q_table_view())

    @property
    def visit_counts(self) -> npt.NDArray[np.int64]:
        """Zero-copy `(S, A)` state-action visit counts `N(s, a)`."""
        return np.asarray(self._cpp.visit_counts_view())

    @property
    def policy(self) -> npt.NDArray[np.int64]:
        """Greedy deterministic policy `argmax_a Q(s, a)` of shape `(S,)`."""
        return np.argmax(self.q_table, axis=1).astype(np.int64)

    @property
    def history(self) -> dict[str, npt.NDArray[Any]]:
        """Episode training telemetry (`episode_returns`, `episode_lengths`, `epsilons`, `mean_td_errors`)."""
        h = self._cpp.history
        return {
            "episode_returns": np.asarray(h.episode_returns, dtype=np.float64),
            "episode_lengths": np.asarray(h.episode_lengths, dtype=np.int64),
            "epsilons": np.asarray(h.epsilons, dtype=np.float64),
            "mean_td_errors": np.asarray(h.mean_td_errors, dtype=np.float64),
        }

    def reset_parameters(self) -> None:
        self._cpp.reset_parameters()

    def _validate_discrete_env(self, env: Environment) -> None:
        if not isinstance(env.observation_space, Discrete) or not isinstance(env.action_space, Discrete):
            raise TypeError("Tabular agents require discrete observation and action spaces")
        if env.observation_space.n != self.num_states or env.action_space.n != self.num_actions:
            raise ValueError(
                f"Environment spaces ({env.observation_space.n}, {env.action_space.n}) "
                f"do not match agent ({self.num_states}, {self.num_actions})"
            )

    def _advance_python_episode_policy(self, episode: int) -> None:
        if episode > 0:
            self._cpp.policy.on_episode_end()

    def _try_fast_cpp_fit(
        self,
        env: Environment,
        episodes: int,
        max_steps_per_episode: int,
    ) -> bool:
        """Dispatch directly to native C++ training loop if `env` wraps a C++ environment."""
        if isinstance(env, MdpEnvironment):
            self._cpp.fit_mdp_env(env._cpp, int(episodes), int(max_steps_per_episode))
            return True
        if isinstance(env, GridWorld):
            self._cpp.fit_grid_world(env._cpp, int(episodes), int(max_steps_per_episode))
            return True
        if isinstance(env, FrozenLake):
            self._cpp.fit_frozen_lake(env._cpp, int(episodes), int(max_steps_per_episode))
            return True
        if isinstance(env, CliffWalking):
            self._cpp.fit_cliff_walking(env._cpp, int(episodes), int(max_steps_per_episode))
            return True
        if isinstance(env, MultiArmedBandit):
            self._cpp.fit_bandit(env._cpp, int(episodes), int(max_steps_per_episode))
            return True
        return False

    @abstractmethod
    def _fit_python_env(
        self,
        env: Environment,
        episodes: int,
        max_steps_per_episode: int,
    ) -> None:
        """Fallback episode loop for custom pure-Python `Environment` subclasses."""

    def fit(
        self,
        env: Environment,
        episodes: int = 500,
        max_steps_per_episode: int = 1000,
    ) -> BaseTabularAgent:
        """Train the agent on `env` for `episodes` episodes and return `self`."""
        self._validate_discrete_env(env)
        if not self._try_fast_cpp_fit(env, episodes, max_steps_per_episode):
            self._fit_python_env(env, int(episodes), int(max_steps_per_episode))
        return self

    def predict(self, state: StateId, deterministic: bool = True) -> ActionId:
        """Select greedy (`deterministic=True`) or policy-sampled (`deterministic=False`) action."""
        return int(self._cpp.predict(int(state), bool(deterministic)))

    def explain(self, state: StateId) -> dict[str, Any]:
        """Return white-box Q-values, advantages, visit counts, entropy, and uncertainty for `state`."""
        return format_tabular_explanation(self._cpp.explain_state(int(state)))
