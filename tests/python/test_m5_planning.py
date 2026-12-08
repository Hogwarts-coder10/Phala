# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 V SS Karthik

import numpy as np
import pytest

from phala.agents import DynaQ, EpsilonSchedule, NStepSARSA, SARSA
from phala.core import StepResult
from phala.env import Discrete, Environment, GridWorld


def test_one_step_nstep_sarsa_matches_sarsa() -> None:
    sched = EpsilonSchedule(initial_epsilon=0.5, min_epsilon=0.05, decay_rate=0.99)
    sarsa1 = SARSA(16, 4, learning_rate=0.15, discount_factor=0.99, schedule=sched, seed=99)
    nstep1 = NStepSARSA(16, 4, n_steps=1, learning_rate=0.15, discount_factor=0.99, schedule=sched, seed=99)

    gw1 = GridWorld(rows=4, cols=4, start=(0, 0), goal=(3, 3), obstacles=[(1, 1)], slip_prob=0.0, seed=42)
    gw2 = GridWorld(rows=4, cols=4, start=(0, 0), goal=(3, 3), obstacles=[(1, 1)], slip_prob=0.0, seed=42)

    sarsa1.fit(gw1, episodes=120, max_steps_per_episode=80)
    nstep1.fit(gw2, episodes=120, max_steps_per_episode=80)

    np.testing.assert_allclose(sarsa1.q_table, nstep1.q_table, atol=1e-12)
    np.testing.assert_allclose(sarsa1.history["episode_returns"], nstep1.history["episode_returns"], atol=1e-12)


def test_nstep_sarsa_multistep_convergence() -> None:
    gw = GridWorld(rows=4, cols=4, start=(0, 0), goal=(3, 3), obstacles=[(1, 1)], slip_prob=0.0, seed=12)
    sched = EpsilonSchedule(initial_epsilon=1.0, min_epsilon=0.05, decay_rate=0.985)
    agent = NStepSARSA(16, 4, n_steps=4, learning_rate=0.2, discount_factor=0.99, schedule=sched, seed=77)
    agent.fit(gw, episodes=300, max_steps_per_episode=100)

    assert agent.n_steps == 4
    assert float(np.mean(agent.history["episode_returns"][-50:])) > 0.70


def test_dyna_q_planning_speedup_and_model_explain() -> None:
    wall = [(1, 4), (2, 4), (3, 4), (4, 4), (5, 4), (6, 4)]
    fixed_eps = EpsilonSchedule(initial_epsilon=0.1, min_epsilon=0.1, decay_rate=1.0)

    dyna_0 = DynaQ(64, 4, planning_steps=0, learning_rate=0.25, discount_factor=0.99, schedule=fixed_eps, seed=21)
    dyna_25 = DynaQ(64, 4, planning_steps=25, learning_rate=0.25, discount_factor=0.99, schedule=fixed_eps, seed=21)

    dyna_0.fit(GridWorld(8, 8, (0, 0), (7, 7), obstacles=wall, slip_prob=0.0, seed=5), episodes=15, max_steps_per_episode=250)
    dyna_25.fit(GridWorld(8, 8, (0, 0), (7, 7), obstacles=wall, slip_prob=0.0, seed=5), episodes=15, max_steps_per_episode=250)

    avg_0 = float(np.mean(dyna_0.history["episode_returns"][5:]))
    avg_25 = float(np.mean(dyna_25.history["episode_returns"][5:]))
    assert avg_25 > 0.30
    assert avg_25 > avg_0 + 0.50

    model = dyna_25.learned_model
    assert model["known"].shape == (64, 4)
    assert model["next_state"].shape == (64, 4)

    exp = dyna_25.explain(0)
    assert exp["observed_pair_count"] == dyna_25.observed_pair_count
    assert "Learned model coverage:" in exp["summary"]
    for action_info in exp["actions"]:
        lm = action_info["learned_model"]
        assert set(lm.keys()) == {"known", "next_state", "reward", "terminated"}
        if lm["known"]:
            assert isinstance(lm["next_state"], int)
            assert isinstance(lm["reward"], float)
        else:
            assert lm["next_state"] is None


def test_planning_agents_custom_python_env() -> None:
    class ChainEnv(Environment):
        @property
        def observation_space(self) -> Discrete:
            return Discrete(3)

        @property
        def action_space(self) -> Discrete:
            return Discrete(2)

        def reset(self, seed: int | None = None) -> tuple[int, dict[str, object]]:
            self._s = 0
            return 0, {}

        def step(self, action: int) -> StepResult:
            if action == 1:
                self._s += 1
                done = self._s >= 2
                return StepResult(self._s, 5.0 if done else 0.0, done, False, {})
            return StepResult(self._s, -0.5, False, False, {})

    sched = EpsilonSchedule(initial_epsilon=0.8, min_epsilon=0.05, decay_rate=0.95)
    nstep = NStepSARSA(3, 2, n_steps=2, learning_rate=0.3, schedule=sched, seed=4).fit(ChainEnv(), episodes=60, max_steps_per_episode=15)
    dyna = DynaQ(3, 2, planning_steps=5, learning_rate=0.3, schedule=sched, seed=4).fit(ChainEnv(), episodes=40, max_steps_per_episode=15)

    assert nstep.predict(0) == 1
    assert dyna.predict(0) == 1
