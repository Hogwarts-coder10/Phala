# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 V SS Karthik

from __future__ import annotations

import numpy as np

from phala.agents import REINFORCE, REINFORCEConfig


def test_discounted_returns_exact() -> None:
    agent = REINFORCE(
        state_dim=2,
        num_actions=2,
        config=REINFORCEConfig(discount_factor=0.9, seed=42),
    )
    returns = agent.compute_returns([1.0, 2.0, 3.0])
    expected = np.array([
        1.0 + 0.9 * 2.0 + 0.81 * 3.0,
        2.0 + 0.9 * 3.0,
        3.0,
    ])
    assert np.allclose(returns, expected)


def test_action_probs_and_explain() -> None:
    agent = REINFORCE(
        state_dim=4,
        num_actions=3,
        config=REINFORCEConfig(hidden_sizes=(8,), use_baseline=True, seed=7),
    )
    info = agent.explain([0.1, -0.2, 0.05, 0.3])
    probs = np.asarray(info["action_probs"])
    assert probs.shape == (3,)
    assert np.isclose(np.sum(probs), 1.0)
    assert np.all(probs > 0.0)
    assert info["entropy"] >= 0.0
    assert info["state_value"] is not None
    assert info["use_baseline"] is True


def test_update_episode_and_seed_determinism() -> None:
    states = [[0.1, 0.2], [0.2, -0.1], [-0.3, 0.4], [0.0, 0.1]]
    actions = [0, 1, 1, 0]
    rewards = [1.0, 1.0, 0.5, 2.0]

    cfg_a = REINFORCEConfig(hidden_sizes=(8,), use_baseline=True, entropy_coef=0.01, seed=99)
    cfg_b = REINFORCEConfig(hidden_sizes=(8,), use_baseline=True, entropy_coef=0.01, seed=99)
    a = REINFORCE(state_dim=2, num_actions=2, config=cfg_a)
    b = REINFORCE(state_dim=2, num_actions=2, config=cfg_b)

    stats_a = a.update_episode(states, actions, rewards)
    stats_b = b.update_episode(states, actions, rewards)

    assert np.isfinite(stats_a["policy_loss"])
    assert np.isfinite(stats_a["value_loss"])
    assert np.isclose(stats_a["policy_loss"], stats_b["policy_loss"])
    assert np.isclose(stats_a["value_loss"], stats_b["value_loss"])
    assert np.allclose(a.action_probs(states[0]), b.action_probs(states[0]))

