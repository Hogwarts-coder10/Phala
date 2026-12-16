# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 V SS Karthik

from __future__ import annotations

from typing import Any, Literal

import numpy as np
import numpy.typing as npt

from phala import _core
from phala.agents.base import EpsilonSchedule, resolve_agent_seed, resolve_cpp_policy
from phala.core.types import ActionId

from phala.env.base import Environment
from phala.env.continuous import CartPole, MountainCar
from phala.env.spaces import Box, Discrete
from phala.features.extractors import FeatureExtractor
from phala.policies.base import BasePolicy


class SemiGradientSarsaLambda:
    """Semi-Gradient SARSA(lambda) with linear function approximation over continuous states."""

    def __init__(
        self,
        extractor: FeatureExtractor,
        num_actions: int,
        learning_rate: float = 0.05,
        discount_factor: float = 0.99,
        lam: float = 0.8,
        trace_mode: Literal["accumulating", "replacing"] = "replacing",
        schedule: EpsilonSchedule | None = None,
        seed: int | None = None,
        policy: BasePolicy | None = None,
    ) -> None:
        if not isinstance(extractor, FeatureExtractor):
            raise TypeError(f"Expected FeatureExtractor, got {type(extractor).__name__}")
        mode_enum = (
            _core.CppTraceMode.Accumulating
            if trace_mode == "accumulating"
            else _core.CppTraceMode.Replacing
        )
        sched = schedule or EpsilonSchedule()
        self.extractor = extractor
        self._behavior_policy = policy
        self._cpp = _core.CppSemiGradientSarsaLambdaAgent(
            extractor._cpp,
            int(num_actions),
            float(learning_rate),
            float(discount_factor),
            float(lam),
            mode_enum,
            sched.to_cpp(),
            resolve_agent_seed(seed),
            resolve_cpp_policy(policy),
        )

    @property
    def state_dim(self) -> int:
        return int(self._cpp.state_dim)

    @property
    def num_features(self) -> int:
        return int(self._cpp.num_features)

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
    def weights(self) -> npt.NDArray[np.float64]:
        """Zero-copy `(A, D)` weight matrix `W`."""
        return np.asarray(self._cpp.weights_view())

    @property
    def eligibility_traces(self) -> npt.NDArray[np.float64]:
        """Zero-copy `(A, D)` eligibility trace matrix `Z`."""
        return np.asarray(self._cpp.eligibility_traces_view())

    @property
    def history(self) -> dict[str, npt.NDArray[Any]]:
        h = self._cpp.history
        return {
            "episode_returns": np.asarray(h.episode_returns, dtype=np.float64),
            "episode_lengths": np.asarray(h.episode_lengths, dtype=np.int64),
            "epsilons": np.asarray(h.epsilons, dtype=np.float64),
            "mean_td_errors": np.asarray(h.mean_td_errors, dtype=np.float64),
        }

    def reset_parameters(self) -> None:
        self._cpp.reset_parameters()

    def reset_traces(self) -> None:
        self._cpp.reset_traces()

    def q_values(self, state: npt.ArrayLike) -> npt.NDArray[np.float64]:
        vec = [float(x) for x in np.asarray(state, dtype=np.float64).ravel()]
        return np.asarray(self._cpp.q_values(vec), dtype=np.float64)

    def predict(self, state: npt.ArrayLike, deterministic: bool = True) -> ActionId:
        vec = [float(x) for x in np.asarray(state, dtype=np.float64).ravel()]
        return int(self._cpp.predict(vec, bool(deterministic)))

    def fit(
        self,
        env: Environment,
        episodes: int = 200,
        max_steps_per_episode: int = 500,
    ) -> SemiGradientSarsaLambda:
        if not isinstance(env.observation_space, Box) or not isinstance(env.action_space, Discrete):
            raise TypeError("SemiGradientSarsaLambda requires Box observations and Discrete actions")

        obs_dim = int(np.prod(env.observation_space.shape))
        if obs_dim != self.state_dim or env.action_space.n != self.num_actions:
            raise ValueError("Environment dimensions do not match SemiGradientSarsaLambda")

        if isinstance(env, CartPole):
            self._cpp.fit_cart_pole(env._cpp, int(episodes), int(max_steps_per_episode))
            return self
        if isinstance(env, MountainCar):
            self._cpp.fit_mountain_car(env._cpp, int(episodes), int(max_steps_per_episode))
            return self

        # Fallback rollout loop for custom Python Box environments
        for _ in range(int(episodes)):
            self.reset_traces()
            obs_out = env.reset()
            s = obs_out[0] if isinstance(obs_out, tuple) else obs_out
            s_vec = [float(x) for x in np.asarray(s, dtype=np.float64).ravel()]
            a = self.predict(s_vec, deterministic=False)

            for t in range(int(max_steps_per_episode)):
                step_out = env.step(a)
                if hasattr(step_out, "observation"):
                    s_next, reward, terminated, truncated = (
                        step_out.observation,
                        float(step_out.reward),
                        bool(step_out.terminated),
                        bool(step_out.truncated),
                    )
                else:
                    s_next, reward, terminated, truncated, _ = step_out

                if not terminated and not truncated and t + 1 == int(max_steps_per_episode):
                    truncated = True

                s_next_vec = [float(x) for x in np.asarray(s_next, dtype=np.float64).ravel()]
                a_next = 0 if terminated else self.predict(s_next_vec, deterministic=False)
                flags = _core.StepFlags(terminated=terminated, truncated=truncated)
                self._cpp.update_step(s_vec, int(a), reward, s_next_vec, int(a_next), flags)

                if terminated or truncated:
                    break
                s_vec = s_next_vec
                a = a_next
        return self

    def explain(self, state: npt.ArrayLike) -> dict[str, Any]:
        vec = [float(x) for x in np.asarray(state, dtype=np.float64).ravel()]
        cpp_exp = self._cpp.explain_state(vec)
        return {
            "state": [float(x) for x in cpp_exp.state],
            "state_value": float(cpp_exp.state_value),
            "greedy_action": int(cpp_exp.greedy_action),
            "policy_entropy": float(cpp_exp.policy_entropy),
            "feature_l2_norm": float(cpp_exp.feature_l2_norm),
            "active_feature_count": int(cpp_exp.active_feature_count),
            "actions": [
                {
                    "action": int(info.action),
                    "q_value": float(info.q_value),
                    "advantage": float(info.advantage),
                    "policy_prob": float(info.policy_prob),
                    "is_greedy": bool(info.is_greedy),
                }
                for info in cpp_exp.actions
            ],
            "summary": str(cpp_exp.summary),
        }

