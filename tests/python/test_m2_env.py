# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 V SS Karthik

import numpy as np
import pytest

from phala.env import (
    Box,
    CliffWalking,
    Discrete,
    FrozenLake,
    GridWorld,
    MdpEnvironment,
    MultiArmedBandit,
    TabularMDP,
)


def test_discrete_and_box_spaces() -> None:
    rng = np.random.default_rng(123)

    d = Discrete(4)
    assert d.contains(0)
    assert d.contains(3)
    assert not d.contains(-1)
    assert not d.contains(4)
    assert not d.contains(True)
    for _ in range(20):
        assert d.contains(d.sample(rng))

    b = Box(low=-1.0, high=2.0, shape=(3,))
    assert b.shape == (3,)
    assert b.contains(np.array([0.0, -1.0, 2.0]))
    assert not b.contains(np.array([0.0, -1.1, 2.0]))
    for _ in range(20):
        assert b.contains(b.sample(rng))


def test_tabular_mdp_tensor_views_and_describe() -> None:
    P = np.zeros((2, 2, 2), dtype=np.float64)
    P[0, 0] = [0.3, 0.7]
    P[0, 1] = [1.0, 0.0]
    P[1, 0] = [0.0, 1.0]
    P[1, 1] = [0.0, 1.0]

    R = np.zeros((2, 2, 2), dtype=np.float64)
    R[0, 0, 1] = 5.0

    mdp = TabularMDP(2, 2, P, R, terminal_states=[1], discount_factor=0.95)
    assert mdp.P.shape == (2, 2, 2)
    assert mdp.R.shape == (2, 2, 2)
    np.testing.assert_allclose(mdp.P.sum(axis=-1), 1.0)
    assert mdp.is_terminal(1)
    assert mdp.expected_reward(0, 0) == pytest.approx(3.5)

    branches = mdp.describe_transition(0, 0)
    assert len(branches) == 2
    assert branches[1]["next_state"] == 1
    assert branches[1]["probability"] == pytest.approx(0.7)

    env = MdpEnvironment(mdp, max_steps=10, seed=42)
    obs, info = env.reset()
    assert obs == 0
    assert info["is_terminal"] is False


def test_classic_environments() -> None:
    bandit = MultiArmedBandit([0.1, 2.0, -1.0], reward_stddev=0.0, seed=10)
    assert bandit.optimal_action == 1
    obs, _ = bandit.reset()
    assert obs == 0
    res = bandit.step(1)
    assert res.reward == pytest.approx(2.0)

    gw = GridWorld(rows=3, cols=3, start=(0, 0), goal=(2, 2), slip_prob=0.1, seed=99)
    np.testing.assert_allclose(gw.mdp.P.sum(axis=-1), 1.0)
    s0, info = gw.reset()
    assert s0 == 0
    assert info["coord"] == (0, 0)

    lake = FrozenLake(is_slippery=True, map_size=4, seed=7)
    assert lake.mdp.num_states == 16
    np.testing.assert_allclose(lake.mdp.P.sum(axis=-1), 1.0)

    cliff = CliffWalking(seed=7)
    assert cliff.mdp.num_states == 48
    start, _ = cliff.reset()
    assert start == 36
    step_res = cliff.step(1)  # Step into cliff
    assert step_res.observation == 36
    assert step_res.reward == pytest.approx(-100.0)
    assert not step_res.done
