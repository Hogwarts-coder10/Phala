# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 V SS Karthik

from __future__ import annotations

import numpy as np
import pytest

import phala as ph


def test_random_policy_uniform_and_reproducible() -> None:
    p1 = ph.RandomPolicy(num_actions=4, seed=123)
    p2 = ph.RandomPolicy(num_actions=4, seed=123)
    q = np.array([10.0, 0.0, -5.0, 2.0])

    probs = p1.action_probs(q)
    assert probs.shape == (4,)
    assert np.allclose(probs, np.full(4, 0.25))

    actions_1 = [p1.select_action(q) for _ in range(50)]
    actions_2 = [p2.select_action(q) for _ in range(50)]
    assert actions_1 == actions_2


def test_greedy_policy_tie_breaking() -> None:
    policy = ph.GreedyPolicy(num_actions=4, seed=7)
    q = np.array([1.0, 5.0, 5.0, 2.0])

    probs = policy.action_probs(q)
    assert np.allclose(probs, [0.0, 0.5, 0.5, 0.0])

    samples = [policy.select_action(q) for _ in range(500)]
    assert set(samples) == {1, 2}


def test_epsilon_greedy_schedule_and_explain() -> None:
    sched = ph.PolicySchedule(
        initial=0.4, minimum=0.1, mode="linear", decay_steps=3
    )
    policy = ph.EpsilonGreedyPolicy(num_actions=4, schedule=sched, seed=99)
    q = np.array([0.0, 2.0, 0.0, 0.0])

    assert np.isclose(policy.epsilon, 0.4)
    assert np.allclose(policy.action_probs(q), [0.1, 0.7, 0.1, 0.1])

    for _ in range(3):
        policy.on_episode_end()
    assert np.isclose(policy.epsilon, 0.1)
    assert np.allclose(policy.action_probs(q), [0.025, 0.925, 0.025, 0.025])

    exp = policy.explain(q)
    assert exp["policy"] == "EpsilonGreedyPolicy"
    assert exp["greedy_action"] == 1
    assert exp["entropy"] > 0.0

    policy.reset()
    assert policy.episode_count == 0
    assert np.isclose(policy.epsilon, 0.4)


def test_softmax_policy_stability_and_temperature() -> None:
    policy = ph.SoftmaxPolicy(num_actions=3, temperature=0.5, seed=42)
    extreme_q = np.array([1000.0, 1001.0, 999.0])

    probs = policy.action_probs(extreme_q)
    assert np.isclose(np.sum(probs), 1.0)
    assert probs[1] > probs[0] > probs[2]


def test_agents_with_custom_policies() -> None:
    env = ph.GridWorld(rows=4, cols=4, seed=42)

    softmax_pol = ph.SoftmaxPolicy(
        num_actions=4,
        schedule=ph.PolicySchedule(initial=1.0, minimum=0.1, decay_rate=0.98),
        seed=42,
    )
    q_agent = ph.QLearning(
        num_states=16, num_actions=4, learning_rate=0.2, policy=softmax_pol, seed=42
    )
    q_agent.fit(env, episodes=150)
    assert q_agent.behavior_policy is softmax_pol
    exp = q_agent.explain(0)
    assert "SoftmaxPolicy" in exp["summary"]
    assert np.isclose(sum(a["policy_prob"] for a in exp["actions"]), 1.0)

    esarsa = ph.ExpectedSARSA(
        num_states=16,
        num_actions=4,
        policy=ph.EpsilonGreedyPolicy(num_actions=4, epsilon=0.15, seed=7),
        seed=7,
    )
    esarsa.fit(env, episodes=100)
    assert np.isclose(esarsa.current_epsilon, 0.15)

    dyna = ph.DynaQ(
        num_states=16,
        num_actions=4,
        planning_steps=5,
        policy=ph.EpsilonGreedyPolicy(num_actions=4, epsilon=0.1, seed=11),
        seed=11,
    )
    dyna.fit(env, episodes=80)
    assert dyna.observed_pair_count > 0
