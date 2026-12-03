# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 V SS Karthik

import numpy as np
import pytest

from phala.dp import PolicyEvaluation, PolicyIteration, ValueIteration
from phala.env import CliffWalking, FrozenLake, GridWorld


def test_policy_evaluation_stochastic_and_deterministic() -> None:
    lake = FrozenLake(is_slippery=True, map_size=4, seed=42)
    mdp = lake.mdp

    uniform_pi = np.full((mdp.num_states, mdp.num_actions), 0.25, dtype=np.float64)
    pe = PolicyEvaluation(theta=1e-10).solve(mdp, uniform_pi)
    assert pe.converged
    assert pe.values[0] == pytest.approx(0.012356137, rel=1e-5)

    det_pi = np.zeros(mdp.num_states, dtype=np.int64)
    pe_det = PolicyEvaluation(theta=1e-10).solve(mdp, det_pi)
    assert pe_det.converged
    assert pe_det.values.shape == (16,)


def test_policy_iteration_equals_value_iteration() -> None:
    gw = GridWorld(
        rows=4,
        cols=4,
        start=(0, 0),
        goal=(3, 3),
        obstacles=[(1, 1)],
        pits=[(1, 3)],
        slip_prob=0.1,
        seed=7,
    )
    pi = PolicyIteration(theta=1e-10).solve(gw.mdp)
    vi = ValueIteration(theta=1e-10).solve(gw.mdp)

    assert pi.converged
    assert vi.converged
    np.testing.assert_allclose(pi.values, vi.values, atol=1e-7)
    np.testing.assert_allclose(pi.q_values, vi.q_values, atol=1e-7)
    np.testing.assert_array_equal(pi.policy, vi.policy)


def test_cliff_walking_dp_and_explain() -> None:
    cliff = CliffWalking(seed=1)
    vi = ValueIteration(theta=1e-10).solve(cliff.mdp)

    assert vi.converged
    assert vi.values[36] == pytest.approx(-13.0, abs=1e-8)
    assert vi.predict(36) == 0  # Up from (3, 0)

    exp = vi.explain(36)
    assert exp["state"] == 36
    assert exp["optimal_action"] == 0
    assert exp["policy_action"] == 0
    assert len(exp["actions"]) == 4

    # Action 1 (Right) from (3, 0) steps onto the cliff -> -100 + V(36) = -113
    right_breakdown = exp["actions"][1]
    assert right_breakdown["q_value"] == pytest.approx(-113.0, abs=1e-8)
    assert right_breakdown["advantage"] == pytest.approx(-100.0, abs=1e-8)
    assert right_breakdown["is_optimal"] is False
    assert "State 36" in exp["summary"]
