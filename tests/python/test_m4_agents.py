# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 V SS Karthik

import numpy as np
import pytest

from phala.agents import (
    DoubleQLearning,
    EpsilonSchedule,
    ExpectedSARSA,
    MonteCarloControl,
    QLearning,
    SARSA,
)
from phala.core import StepResult
from phala.env import CliffWalking, Discrete, Environment, GridWorld


def test_q_learning_gridworld_and_explain() -> None:
    gw = GridWorld(rows=4, cols=4, start=(0, 0), goal=(3, 3), obstacles=[(1, 1)], slip_prob=0.0, seed=42)
    sched = EpsilonSchedule(initial_epsilon=1.0, min_epsilon=0.05, decay_rate=0.99)
    agent = QLearning(gw.mdp.num_states, 4, learning_rate=0.2, discount_factor=0.99, schedule=sched, seed=7)

    agent.fit(gw, episodes=400, max_steps_per_episode=100)
    assert agent.q_table.shape == (16, 4)
    assert agent.visit_counts.shape == (16, 4)
    assert np.mean(agent.history["episode_returns"][-50:]) > 0.70

    exp = agent.explain(0)
    assert exp["state"] == 0
    assert exp["total_visits"] > 0
    assert 0.0 < exp["uncertainty_score"] < 1.0
    assert len(exp["actions"]) == 4
    greedy = exp["greedy_action"]
    assert exp["actions"][greedy]["is_greedy"] is True
    assert exp["actions"][greedy]["advantage"] == pytest.approx(0.0)


def test_sarsa_vs_q_learning_cliff_walking() -> None:
    sched = EpsilonSchedule(initial_epsilon=0.1, min_epsilon=0.1, decay_rate=1.0)
    sarsa = SARSA(48, 4, learning_rate=0.3, discount_factor=1.0, schedule=sched, seed=99)
    qlearn = QLearning(48, 4, learning_rate=0.3, discount_factor=1.0, schedule=sched, seed=99)

    sarsa.fit(CliffWalking(seed=7), episodes=600, max_steps_per_episode=300)
    qlearn.fit(CliffWalking(seed=7), episodes=600, max_steps_per_episode=300)

    sarsa_late = float(np.mean(sarsa.history["episode_returns"][-150:]))
    q_late = float(np.mean(qlearn.history["episode_returns"][-150:]))
    assert sarsa_late > -35.0
    assert sarsa_late > q_late


def test_mc_expected_sarsa_double_q_and_custom_python_env() -> None:
    gw = GridWorld(rows=3, cols=3, start=(0, 0), goal=(2, 2), slip_prob=0.0, seed=11)
    sched = EpsilonSchedule(initial_epsilon=1.0, min_epsilon=0.05, decay_rate=0.985)

    mc = MonteCarloControl(9, 4, discount_factor=0.99, first_visit=True, schedule=sched, seed=1).fit(gw, 350, 50)
    esarsa = ExpectedSARSA(9, 4, learning_rate=0.25, discount_factor=0.99, schedule=sched, seed=2).fit(gw, 350, 50)
    dbl_q = DoubleQLearning(9, 4, learning_rate=0.25, discount_factor=0.99, schedule=sched, seed=3).fit(gw, 350, 50)

    assert mc.history["episode_returns"][-1] > 0.5
    assert esarsa.history["episode_returns"][-1] > 0.5
    assert dbl_q.history["episode_returns"][-1] > 0.5
    assert dbl_q.q_table_a.shape == (9, 4)
    assert dbl_q.q_table_b.shape == (9, 4)

    # Custom pure-Python Environment fallback check
    class TwoStepChain(Environment):
        def __init__(self) -> None:
            self._s = 0

        @property
        def observation_space(self) -> Discrete:
            return Discrete(2)

        @property
        def action_space(self) -> Discrete:
            return Discrete(2)

        def reset(self, seed: int | None = None) -> tuple[int, dict[str, object]]:
            self._s = 0
            return 0, {}

        def step(self, action: int) -> StepResult:
            if action == 1:
                return StepResult(observation=1, reward=10.0, terminated=True, truncated=False, info={})
            return StepResult(observation=0, reward=-1.0, terminated=False, truncated=False, info={})

    py_agent = QLearning(2, 2, learning_rate=0.5, schedule=sched, seed=5).fit(TwoStepChain(), episodes=50, max_steps_per_episode=10)
    assert py_agent.predict(0) == 1
