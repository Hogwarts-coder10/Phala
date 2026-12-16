# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 V SS Karthik

"""
Phala v0.2.0 Hardening, Boundary Safety & Serialization Audit (Blueprint M18)
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from phala.agents import (
    DoubleQLearning,
    PrioritizedSweeping,
    QLearning,
    SARSALambda,
    SemiGradientSarsaLambda,
)
from phala.env import CartPole, GridWorld, MountainCar, TabularMDP
from phala.evaluation import EvalConfig, evaluate_policy
from phala.training import load_checkpoint, save_checkpoint
from phala.features import RBFFeatures, TileCoding


def test_zero_copy_views_share_cpp_memory_and_stay_aligned() -> None:
    q_agent = QLearning(num_states=16, num_actions=4, learning_rate=0.5, seed=42)
    q_view = q_agent.q_table
    assert q_view.shape == (16, 4)
    assert not q_view.flags.owndata  # backed directly by C++ std::vector<double>

    env = GridWorld(rows=4, cols=4, seed=42)
    q_agent.fit(env, episodes=25, max_steps_per_episode=100)
    # View reflects in-place C++ updates without re-fetching
    assert np.any(q_view != 0.0)
    assert np.array_equal(q_view, q_agent.q_table)

    mc = MountainCar(max_steps=200, seed=7)
    tc = TileCoding(mc.observation_space.low, mc.observation_space.high, tiles_per_dim=[6, 6], num_tilings=4)
    lin_agent = SemiGradientSarsaLambda(extractor=tc, num_actions=3, seed=7)
    w_view = lin_agent.weights
    assert w_view.shape == (3, 144)
    assert not w_view.flags.owndata
    lin_agent.fit(mc, episodes=10, max_steps_per_episode=200)
    assert np.any(w_view != 0.0)


def test_large_state_space_scalability_and_sparse_traces() -> None:
    # 10,000-state MDP stress test (40,000 state-action pairs)
    num_states = 10_000
    num_actions = 4
    agent = SARSALambda(
        num_states=num_states,
        num_actions=num_actions,
        learning_rate=0.1,
        discount_factor=0.99,
        lambda_=0.85,
        trace_mode="replacing",
        seed=99,
    )
    assert agent.q_table.shape == (10_000, 4)
    assert agent.eligibility_traces.shape == (10_000, 4)
    agent.reset_parameters()
    assert np.all(agent.q_table == 0.0)
    assert np.all(agent.eligibility_traces == 0.0)


def test_cpp_exception_propagation_across_nanobind_boundary() -> None:
    with pytest.raises(Exception):
        TabularMDP(
            num_states=2,
            num_actions=2,
            transition_probs=np.ones((2, 2, 2), dtype=np.float64),  # invalid row sums != 1
            rewards=np.zeros((2, 2, 2), dtype=np.float64),
        )

    with pytest.raises(ValueError):
        TileCoding(low=[1.0, 0.0], high=[0.0, 1.0], tiles_per_dim=[4, 4], num_tilings=4)

    with pytest.raises(ValueError):
        RBFFeatures(low=[0.0], high=[1.0], centers_per_dim=[5], sigma=-0.1)


def test_checkpoint_round_trip_across_tabular_double_q_and_linear_agents(tmp_path: Path) -> None:
    # 1. DoubleQLearning dual Q_A / Q_B restoration
    env = GridWorld(rows=4, cols=4, seed=12)
    dbl = DoubleQLearning(num_states=16, num_actions=4, learning_rate=0.2, seed=12)
    dbl.fit(env, episodes=80, max_steps_per_episode=100)

    ckpt_dbl = tmp_path / "double_q.json"
    save_checkpoint(dbl, ckpt_dbl, metadata={"milestone": "M18"})

    dbl_restored = DoubleQLearning(num_states=16, num_actions=4, learning_rate=0.2, seed=12)
    meta = load_checkpoint(dbl_restored, ckpt_dbl)
    assert meta["metadata"]["milestone"] == "M18"
    assert np.allclose(dbl.q_table, dbl_restored.q_table)
    assert np.allclose(dbl.q_table_a, dbl_restored.q_table_a)
    assert np.allclose(dbl.q_table_b, dbl_restored.q_table_b)

    # 2. SemiGradientSarsaLambda weight restoration + deterministic policy parity
    mc = MountainCar(max_steps=200, seed=7)
    tc = TileCoding(mc.observation_space.low, mc.observation_space.high, tiles_per_dim=[8, 8], num_tilings=8)
    lin = SemiGradientSarsaLambda(extractor=tc, num_actions=3, learning_rate=0.5 / 8.0, discount_factor=1.0, lam=0.9, seed=7)
    lin.fit(mc, episodes=60, max_steps_per_episode=200)

    ckpt_lin = tmp_path / "linear_sarsa.json"
    save_checkpoint(lin, ckpt_lin)

    lin_restored = SemiGradientSarsaLambda(extractor=tc, num_actions=3, learning_rate=0.5 / 8.0, discount_factor=1.0, lam=0.9, seed=7)
    load_checkpoint(lin_restored, ckpt_lin)
    assert np.allclose(lin.weights, lin_restored.weights)

    obs, _ = mc.reset(seed=7)
    assert lin.predict(obs, deterministic=True) == lin_restored.predict(obs, deterministic=True)
    eval_orig = evaluate_policy(lin, MountainCar(max_steps=200, seed=15), EvalConfig(episodes=3, deterministic=True))
    eval_rest = evaluate_policy(lin_restored, MountainCar(max_steps=200, seed=15), EvalConfig(episodes=3, deterministic=True))
    assert eval_orig.mean_return == pytest.approx(eval_rest.mean_return)
