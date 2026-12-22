# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 V SS Karthik

from __future__ import annotations

import numpy as np

from phala.agents import DQN, DQNConfig, DoubleDQN, DuelingDQN


def test_terminated_vs_truncated_bootstrapping() -> None:
    agent = DQN(state_dim=2, num_actions=2, config=DQNConfig(discount_factor=0.9, seed=42))
    rewards = np.array([1.0, 1.0], dtype=np.float64)
    next_states = np.array([[0.5, -0.5], [0.5, -0.5]], dtype=np.float64)
    # Row 0: terminated (no bootstrap); Row 1: truncated (must bootstrap)
    terminated = np.array([1.0, 0.0], dtype=np.float64)

    targets = agent.compute_targets(rewards, next_states, terminated)
    expected_next = np.max(agent.q_values(next_states[1]))
    assert np.isclose(targets[0], 1.0)
    assert np.isclose(targets[1], 1.0 + 0.9 * expected_next)


def test_double_dqn_decouples_action_selection() -> None:
    cfg = DQNConfig(hidden_sizes=(8,), discount_factor=0.99, seed=7)
    agent = DoubleDQN(state_dim=2, num_actions=3, config=cfg)

    # Perturb online net so online and target disagree on argmax
    for p in agent.online_net.parameters():
        arr = p.numpy().copy()
        arr += 0.25
        p.copy_from_numpy(arr)

    ns = np.array([[0.2, 0.4]], dtype=np.float64)
    t_double = agent.compute_targets(np.array([0.0]), ns, np.array([0.0]))[0]
    chosen = int(np.argmax(agent.q_values(ns[0])))
    tgt_q = agent.target_net.forward(
        __import__("phala.nn", fromlist=["Tensor"]).Tensor.from_numpy(ns)
    ).numpy()[0, chosen]
    assert np.isclose(t_double, 0.99 * tgt_q)


def test_dueling_dqn_explain_and_per_step() -> None:
    cfg = DQNConfig(
        hidden_sizes=(16,),
        batch_size=4,
        buffer_capacity=32,
        learning_starts=4,
        prioritized=True,
        per_beta_start=0.4,
        per_beta_steps=100,
        tau=0.5,
        seed=11,
    )
    agent = DuelingDQN(state_dim=4, num_actions=2, config=cfg)

    for i in range(6):
        s = [0.1 * i, -0.1 * i, 0.05, 0.0]
        ns = [0.1 * (i + 1), -0.1 * i, 0.05, 0.0]
        agent.replay_buffer.push(s, i % 2, 1.0, ns, terminated=False, truncated=False)

    loss = agent.train_step()
    assert loss is not None and np.isfinite(loss)

    info = agent.explain([0.1, -0.1, 0.0, 0.0])
    assert info["dueling"] is True
    assert info["prioritized"] is True
    assert np.isclose(np.mean(info["advantages"]), 0.0, atol=1e-12)
    assert np.isclose(np.mean(info["q_values"]), info["state_value"], atol=1e-12)

