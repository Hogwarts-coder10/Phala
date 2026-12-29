# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 V SS Karthik

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from phala.agents import (
    A2C,
    A2CConfig,
    DQN,
    DQNConfig,
    DuelingDQN,
    PPO,
    PPOConfig,
    REINFORCE,
    REINFORCEConfig,
)


def test_ppo_save_load_roundtrip(tmp_path: Path) -> None:
    cfg = PPOConfig(hidden_sizes=(16,), activation="tanh", seed=42)
    agent = PPO(state_dim=4, num_actions=2, config=cfg)
    agent.total_steps = 1234

    ckpt = tmp_path / "ppo_cartpole.npz"
    saved = agent.save(ckpt)
    assert saved.exists()

    restored = PPO.load(saved)
    probe = [0.1, -0.2, 0.05, 0.15]

    orig_info = agent.explain(probe)
    rest_info = restored.explain(probe)

    assert restored.state_dim == agent.state_dim
    assert restored.num_actions == agent.num_actions
    assert restored.config == agent.config
    assert restored.total_steps == 1234
    assert np.allclose(orig_info["logits"], rest_info["logits"])
    assert np.allclose(orig_info["action_probs"], rest_info["action_probs"])
    assert np.isclose(orig_info["state_value"], rest_info["state_value"])
    assert orig_info["greedy_action"] == rest_info["greedy_action"]


def test_a2c_save_load_roundtrip(tmp_path: Path) -> None:
    cfg = A2CConfig(hidden_sizes=(16,), activation="tanh", seed=7)
    agent = A2C(state_dim=4, num_actions=2, config=cfg)
    ckpt = tmp_path / "a2c_cartpole"  # verifies auto .npz suffix

    saved = agent.save(ckpt)
    assert saved.suffix == ".npz" and saved.exists()

    restored = A2C.load(saved)
    probe = [-0.05, 0.3, 0.02, -0.1]
    assert np.allclose(agent.action_probs(probe), restored.action_probs(probe))
    assert np.isclose(agent.value(probe), restored.value(probe))


def test_load_rejects_wrong_agent_type(tmp_path: Path) -> None:
    agent = PPO(state_dim=4, num_actions=2, config=PPOConfig(hidden_sizes=(8,), seed=1))
    ckpt = agent.save(tmp_path / "ppo.npz")

    with pytest.raises(ValueError, match="Expected agent_type 'A2C'"):
        A2C.load(ckpt)


def test_dqn_save_load_roundtrip(tmp_path: Path) -> None:
    cfg = DQNConfig(hidden_sizes=(16,), seed=19)
    agent = DQN(state_dim=4, num_actions=2, config=cfg)
    agent.total_steps = 2500
    agent.update_steps = 42

    saved = agent.save(tmp_path / "dqn_cartpole.npz")
    restored = DQN.load(saved)
    probe = [-0.1, 0.15, 0.02, 0.05]

    assert restored.state_dim == agent.state_dim
    assert restored.num_actions == agent.num_actions
    assert restored.config == agent.config
    assert restored.total_steps == 2500
    assert restored.update_steps == 42
    assert np.isclose(restored.current_epsilon, agent.current_epsilon)
    assert np.allclose(agent.q_values(probe), restored.q_values(probe))
    for orig_p, rest_p in zip(agent.target_net.parameters(), restored.target_net.parameters()):
        assert np.allclose(orig_p.numpy(), rest_p.numpy())


def test_dueling_dqn_save_load_roundtrip(tmp_path: Path) -> None:
    cfg = DQNConfig(hidden_sizes=(16,), dueling=True, double_dqn=True, seed=23)
    agent = DuelingDQN(state_dim=4, num_actions=2, config=cfg)

    saved = agent.save(tmp_path / "dueling_dqn.npz")
    restored = DuelingDQN.load(saved)
    probe = [0.05, -0.2, 0.1, 0.03]

    orig_info = agent.explain(probe)
    rest_info = restored.explain(probe)
    assert restored.config.dueling is True
    assert restored.config.double_dqn is True
    assert np.allclose(orig_info["q_values"], rest_info["q_values"])
    assert np.isclose(orig_info["state_value"], rest_info["state_value"])


@pytest.mark.parametrize("use_baseline", [True, False])
def test_reinforce_save_load_roundtrip(tmp_path: Path, use_baseline: bool) -> None:
    cfg = REINFORCEConfig(hidden_sizes=(16,), activation="tanh", use_baseline=use_baseline, seed=11)
    agent = REINFORCE(state_dim=4, num_actions=2, config=cfg)
    agent.total_steps = 800

    saved = agent.save(tmp_path / f"reinforce_b{int(use_baseline)}.npz")
    restored = REINFORCE.load(saved)
    probe = [0.2, -0.1, 0.04, -0.08]

    orig_info = agent.explain(probe)
    rest_info = restored.explain(probe)
    assert restored.state_dim == agent.state_dim
    assert restored.num_actions == agent.num_actions
    assert restored.config == agent.config
    assert restored.total_steps == 800
    assert np.allclose(orig_info["logits"], rest_info["logits"])
    assert np.allclose(orig_info["action_probs"], rest_info["action_probs"])
    if use_baseline:
        assert np.isclose(orig_info["state_value"], rest_info["state_value"])
    else:
        assert restored.value_net is None
        assert rest_info["state_value"] is None

