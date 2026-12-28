# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 V SS Karthik

from __future__ import annotations

import numpy as np

from phala.agents import A2C, A2CConfig, compute_gae


def test_gae_terminal_exact() -> None:
    rewards = [1.0, 2.0]
    values = [0.5, 1.0]
    terminated = [False, True]
    truncated = [False, False]

    gamma, lam = 0.9, 0.95
    adv, ret = compute_gae(
        rewards=rewards,
        values=values,
        next_value=99.0,  # ignored because step 1 is terminal
        terminated=terminated,
        truncated=truncated,
        gamma=gamma,
        gae_lambda=lam,
    )

    delta1 = 2.0 + 0.0 - 1.0
    adv1 = delta1
    delta0 = 1.0 + gamma * 1.0 - 0.5
    adv0 = delta0 + gamma * lam * adv1

    assert np.allclose(adv, [adv0, adv1])
    assert np.allclose(ret, [adv0 + 0.5, adv1 + 1.0])


def test_gae_truncation_bootstraps_next_value() -> None:
    adv, ret = compute_gae(
        rewards=[1.0],
        values=[2.0],
        next_value=10.0,
        terminated=[False],
        truncated=[True],
        gamma=0.9,
        gae_lambda=0.95,
    )
    expected_delta = 1.0 + 0.9 * 10.0 - 2.0
    assert np.allclose(adv, [expected_delta])
    assert np.allclose(ret, [expected_delta + 2.0])


def test_a2c_explain_and_seed_determinism() -> None:
    states = [[0.1, 0.2], [0.2, -0.1], [-0.3, 0.4]]
    actions = [0, 1, 0]
    rewards = [1.0, 0.5, 1.0]
    terminated = [False, False, True]
    truncated = [False, False, False]
    next_state = [0.0, 0.0]

    cfg_a = A2CConfig(hidden_sizes=(8,), n_steps=3, seed=123)
    cfg_b = A2CConfig(hidden_sizes=(8,), n_steps=3, seed=123)
    a = A2C(state_dim=2, num_actions=2, config=cfg_a)
    b = A2C(state_dim=2, num_actions=2, config=cfg_b)

    stats_a = a.update_rollout(states, actions, rewards, terminated, truncated, next_state)
    stats_b = b.update_rollout(states, actions, rewards, terminated, truncated, next_state)

    assert np.isfinite(stats_a["policy_loss"])
    assert np.isfinite(stats_a["value_loss"])
    assert np.isclose(stats_a["policy_loss"], stats_b["policy_loss"])
    assert np.isclose(stats_a["value_loss"], stats_b["value_loss"])

    info = a.explain(states[0])
    assert np.isclose(np.sum(info["action_probs"]), 1.0)
    assert np.isfinite(info["state_value"])
    assert np.allclose(a.action_probs(states[0]), b.action_probs(states[0]))

