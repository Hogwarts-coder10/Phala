# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 V SS Karthik

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from phala.agents import A2C, A2CConfig, PPO, PPOConfig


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

