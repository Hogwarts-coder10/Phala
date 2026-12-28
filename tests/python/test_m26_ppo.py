# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 V SS Karthik

from __future__ import annotations

import numpy as np

from phala.agents import PPO, PPOConfig


def test_ppo_update_and_seed_determinism() -> None:
    states = [[0.1, 0.2], [0.2, -0.1], [-0.3, 0.4], [0.0, 0.1]]
    actions = [0, 1, 0, 1]
    rewards = [1.0, 0.5, 1.0, 0.2]
    terminated = [False, False, False, True]
    truncated = [False, False, False, False]
    next_state = [0.0, 0.0]

    cfg_a = PPOConfig(hidden_sizes=(8,), rollout_steps=4, update_epochs=2, minibatch_size=2, seed=21)
    cfg_b = PPOConfig(hidden_sizes=(8,), rollout_steps=4, update_epochs=2, minibatch_size=2, seed=21)
    a = PPO(state_dim=2, num_actions=2, config=cfg_a)
    b = PPO(state_dim=2, num_actions=2, config=cfg_b)

    old_lp_a = [np.log(a.action_probs(s)[act]) for s, act in zip(states, actions)]
    old_lp_b = [np.log(b.action_probs(s)[act]) for s, act in zip(states, actions)]

    stats_a = a.update_rollout(states, actions, old_lp_a, rewards, terminated, truncated, next_state)
    stats_b = b.update_rollout(states, actions, old_lp_b, rewards, terminated, truncated, next_state)

    assert np.isfinite(stats_a["policy_loss"])
    assert np.isfinite(stats_a["value_loss"])
    assert np.isfinite(stats_a["approx_kl"])
    assert 0.0 <= stats_a["clip_fraction"] <= 1.0

    assert np.isclose(stats_a["policy_loss"], stats_b["policy_loss"])
    assert np.isclose(stats_a["value_loss"], stats_b["value_loss"])
    assert np.allclose(a.action_probs(states[0]), b.action_probs(states[0]))


def test_ppo_explain_structure() -> None:
    agent = PPO(state_dim=4, num_actions=2, config=PPOConfig(hidden_sizes=(8,), seed=7))
    info = agent.explain([0.0, 0.1, -0.05, 0.2])
    probs = np.asarray(info["action_probs"])
    assert probs.shape == (2,)
    assert np.isclose(np.sum(probs), 1.0)
    assert info["entropy"] >= 0.0
    assert np.isfinite(info["state_value"])
    assert info["clip_eps"] == agent.config.clip_eps

