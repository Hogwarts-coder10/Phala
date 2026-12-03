# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 V SS Karthik

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any

import numpy as np
import numpy.typing as npt

from phala import _core
from phala.core.types import ActionId, StateId
from phala.env.mdp import TabularMDP


def format_cpp_explanation(cpp_exp: _core.CppStateExplanation) -> dict[str, Any]:
    """Convert a C++ `CppStateExplanation` into a clean, inspectable Python dictionary."""
    actions: list[dict[str, Any]] = []
    for ab in cpp_exp.actions:
        branches = [
            {
                "next_state": int(b.next_state),
                "probability": float(b.probability),
                "reward": float(b.reward),
                "next_state_value": float(b.next_state_value),
                "discounted_return": float(b.discounted_return),
            }
            for b in ab.branches
        ]
        actions.append(
            {
                "action": int(ab.action),
                "q_value": float(ab.q_value),
                "advantage": float(ab.advantage),
                "policy_prob": float(ab.policy_prob),
                "is_optimal": bool(ab.is_optimal),
                "branches": branches,
            }
        )

    return {
        "state": int(cpp_exp.state),
        "state_value": float(cpp_exp.state_value),
        "optimal_action": int(cpp_exp.optimal_action),
        "policy_action": int(cpp_exp.policy_action),
        "policy_entropy": float(cpp_exp.policy_entropy),
        "actions": actions,
        "summary": str(cpp_exp.summary),
    }


class BaseDpSolver(ABC):
    """Abstract base class for white-box Dynamic Programming solvers on `TabularMDP`."""

    def __init__(self) -> None:
        self._mdp: TabularMDP | None = None
        self._solution: _core.CppDpSolution | None = None

    def _require_solved(self) -> tuple[TabularMDP, _core.CppDpSolution]:
        if self._mdp is None or self._solution is None:
            raise RuntimeError(f"{self.__class__.__name__} has not been solved yet; call solve(mdp) first")
        return self._mdp, self._solution

    @property
    def is_solved(self) -> bool:
        return self._solution is not None

    @property
    def converged(self) -> bool:
        _, sol = self._require_solved()
        return bool(sol.status.converged)

    @property
    def iterations(self) -> int:
        _, sol = self._require_solved()
        return int(sol.status.iterations)

    @property
    def final_bellman_residual(self) -> float:
        _, sol = self._require_solved()
        return float(sol.status.final_bellman_residual)

    @property
    def residual_history(self) -> npt.NDArray[np.float64]:
        _, sol = self._require_solved()
        return np.asarray(sol.status.residual_history, dtype=np.float64)

    @property
    def values(self) -> npt.NDArray[np.float64]:
        """Zero-copy `(S,)` state-value array `V(s)`."""
        _, sol = self._require_solved()
        return np.asarray(sol.values_view())

    @property
    def q_values(self) -> npt.NDArray[np.float64]:
        """Zero-copy `(S, A)` action-value array `Q(s, a)`."""
        _, sol = self._require_solved()
        return np.asarray(sol.q_values_view())

    @property
    def policy(self) -> npt.NDArray[np.int64]:
        """Zero-copy `(S,)` deterministic policy array `pi(s)`."""
        _, sol = self._require_solved()
        return np.asarray(sol.policy_view())

    @property
    def policy_probs(self) -> npt.NDArray[np.float64]:
        """Zero-copy `(S, A)` stochastic policy matrix `pi(a | s)`."""
        _, sol = self._require_solved()
        return np.asarray(sol.policy_probs_view())

    @abstractmethod
    def solve(self, mdp: TabularMDP, *args: Any, **kwargs: Any) -> BaseDpSolver:
        """Run the dynamic programming algorithm on `mdp` and return `self`."""

    def predict(self, state: StateId) -> ActionId:
        """Return the policy action for `state`."""
        mdp, _ = self._require_solved()
        s = int(state)
        if s < 0 or s >= mdp.num_states:
            raise IndexError(f"State {s} out of bounds for num_states={mdp.num_states}")
        return int(self.policy[s])

    def explain(self, state: StateId, branch_tol: float = 1e-12) -> dict[str, Any]:
        """Return a white-box Bellman decomposition of `state` under the solved values."""
        mdp, sol = self._require_solved()
        cpp_exp = _core.cpp_explain_state(mdp.cpp, sol, int(state), float(branch_tol))
        return format_cpp_explanation(cpp_exp)
