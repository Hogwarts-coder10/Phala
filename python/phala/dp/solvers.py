# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 V SS Karthik

from __future__ import annotations

import numpy as np
import numpy.typing as npt

from phala import _core
from phala.dp.base import BaseDpSolver
from phala.env.mdp import TabularMDP


class PolicyEvaluation(BaseDpSolver):
    """Exact iterative Policy Evaluation for deterministic or stochastic policies."""

    def __init__(self, theta: float = 1e-9, max_iterations: int = 10000) -> None:
        super().__init__()
        self.theta = float(theta)
        self.max_iterations = int(max_iterations)

    def solve(
        self,
        mdp: TabularMDP,
        policy: npt.ArrayLike,
    ) -> PolicyEvaluation:
        arr = np.asarray(policy)
        s = mdp.num_states
        a = mdp.num_actions

        if arr.shape == (s,):
            sol = _core.cpp_evaluate_deterministic_policy(
                mdp.cpp,
                [int(act) for act in arr.tolist()],
                self.theta,
                self.max_iterations,
            )
        elif arr.shape == (s, a):
            probs = np.asarray(arr, dtype=np.float64)
            sol = _core.cpp_evaluate_policy(
                mdp.cpp,
                probs.ravel().tolist(),
                self.theta,
                self.max_iterations,
            )
        else:
            raise ValueError(
                f"Policy must have shape ({s},) for deterministic actions or ({s}, {a}) for probabilities, got {arr.shape}"
            )

        self._mdp = mdp
        self._solution = sol
        return self


class PolicyIteration(BaseDpSolver):
    """Exact Policy Iteration alternating evaluation and greedy policy improvement."""

    def __init__(
        self,
        theta: float = 1e-9,
        max_policy_iterations: int = 1000,
        max_eval_iterations: int = 10000,
    ) -> None:
        super().__init__()
        self.theta = float(theta)
        self.max_policy_iterations = int(max_policy_iterations)
        self.max_eval_iterations = int(max_eval_iterations)

    def solve(self, mdp: TabularMDP) -> PolicyIteration:
        sol = _core.cpp_policy_iteration(
            mdp.cpp,
            self.theta,
            self.max_policy_iterations,
            self.max_eval_iterations,
        )
        self._mdp = mdp
        self._solution = sol
        return self


class ValueIteration(BaseDpSolver):
    """Exact Value Iteration using Gauss-Seidel Bellman optimality sweeps."""

    def __init__(self, theta: float = 1e-9, max_iterations: int = 10000) -> None:
        super().__init__()
        self.theta = float(theta)
        self.max_iterations = int(max_iterations)

    def solve(self, mdp: TabularMDP) -> ValueIteration:
        sol = _core.cpp_value_iteration(
            mdp.cpp,
            self.theta,
            self.max_iterations,
        )
        self._mdp = mdp
        self._solution = sol
        return self
