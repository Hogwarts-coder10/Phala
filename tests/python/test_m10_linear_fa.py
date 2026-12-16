# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 V SS Karthik

from __future__ import annotations

import numpy as np
import pytest

from phala.agents import EpsilonSchedule, SemiGradientSarsaLambda
from phala.env import CartPole, MountainCar
from phala.evaluation import EvalConfig, evaluate_policy
from phala.features import RBFFeatures, TileCoding
from phala.training import Trainer, TrainerConfig


def test_continuous_envs_and_feature_extractors() -> None:
    cp = CartPole(max_steps=500, seed=42)
    obs, _ = cp.reset(seed=42)
    assert obs.shape == (4,)
    assert cp.observation_space.contains(obs)
    res = cp.step(1)
    assert res.reward == pytest.approx(1.0)
    assert not res.terminated

    mc = MountainCar(max_steps=200, seed=42)
    m_obs, _ = mc.reset(seed=42)
    assert m_obs.shape == (2,)
    assert mc.observation_space.contains(m_obs)

    tc = TileCoding(mc.observation_space.low, mc.observation_space.high, tiles_per_dim=[8, 8], num_tilings=8)
    assert tc.num_features == 512
    assert len(tc.active_tiles(m_obs)) == 8
    phi_tc = tc.transform(m_obs)
    assert phi_tc.shape == (512,)
    assert np.sum(phi_tc) == pytest.approx(8.0)

    rbf = RBFFeatures(mc.observation_space.low, mc.observation_space.high, centers_per_dim=[5, 5], sigma=0.25)
    phi_rbf = rbf.transform(m_obs)
    assert phi_rbf.shape == (26,)
    assert phi_rbf[-1] == pytest.approx(1.0)


def test_semi_gradient_sarsa_lambda_solves_mountain_car_with_trainer_and_eval() -> None:
    env = MountainCar(max_steps=200, seed=7)
    tc = TileCoding(
        env.observation_space.low,
        env.observation_space.high,
        tiles_per_dim=[8, 8],
        num_tilings=8,
    )
    sched = EpsilonSchedule(initial_epsilon=0.0, min_epsilon=0.0, decay_rate=1.0)
    agent = SemiGradientSarsaLambda(
        extractor=tc,
        num_actions=3,
        learning_rate=0.5 / 8.0,
        discount_factor=1.0,
        lam=0.9,
        trace_mode="replacing",
        schedule=sched,
        seed=42,
    )

    trainer = Trainer(config=TrainerConfig(total_episodes=120, max_steps_per_episode=200, chunk_size=40))
    result = trainer.train(agent, env)
    assert result.episodes_completed == 120
    assert agent.weights.shape == (3, 512)

    metrics = evaluate_policy(
        agent,
        lambda: MountainCar(max_steps=200, seed=100),
        EvalConfig(episodes=5, max_steps=200, deterministic=True, seeds=[100, 200], success_threshold=-165.0),
    )
    assert metrics.mean_return > -165.0
    assert metrics.success_rate is not None and metrics.success_rate >= 0.8

    obs0, _ = env.reset(seed=7)
    exp = agent.explain(obs0)
    assert exp["active_feature_count"] == 8
    assert len(exp["actions"]) == 3


def test_semi_gradient_sarsa_lambda_cartpole() -> None:
    env = CartPole(max_steps=500, seed=11)
    tc = TileCoding(
        low=[-2.4, -3.0, -0.21, -3.5],
        high=[2.4, 3.0, 0.21, 3.5],
        tiles_per_dim=[4, 4, 8, 8],
        num_tilings=8,
    )
    sched = EpsilonSchedule(initial_epsilon=0.5, min_epsilon=0.01, decay_rate=0.985)
    agent = SemiGradientSarsaLambda(
        extractor=tc,
        num_actions=2,
        learning_rate=0.5 / 8.0,
        discount_factor=0.99,
        lam=0.85,
        trace_mode="replacing",
        schedule=sched,
        seed=11,
    )
    agent.fit(env, episodes=250, max_steps_per_episode=500)
    metrics = evaluate_policy(agent, env, EvalConfig(episodes=10, max_steps=500, deterministic=True))
    assert metrics.mean_return > 150.0

