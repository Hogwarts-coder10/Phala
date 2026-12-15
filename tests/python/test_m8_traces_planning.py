# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 V SS Karthik

from __future__ import annotations

import numpy as np

import phala as ph
from phala.core.types import StepResult
from phala.env.base import Environment
from phala.env.spaces import Discrete


def test_sarsa_lambda_and_watkins_q_lambda_convergence_and_views() -> None:
    gw = ph.GridWorld(
        rows=4, cols=4, start=(0, 0), goal=(3, 3), obstacles=[(1, 1)], slip_prob=0.0, seed=42
    )
    sched = ph.EpsilonSchedule(initial_epsilon=1.0, min_epsilon=0.05, decay_rate=0.98)

    sarsa_l = ph.SARSALambda(
        16, 4, learning_rate=0.2, lambda_=0.8, trace_mode="replacing", schedule=sched, seed=7
    ).fit(gw, episodes=220, max_steps_per_episode=100)

    assert sarsa_l.eligibility_traces.shape == (16, 4)
    assert np.mean(sarsa_l.history["episode_returns"][-25:]) > 0.65
    exp = sarsa_l.explain(0)
    assert "SARSA(lambda=0.8" in exp["summary"]

    watkins_l = ph.WatkinsQLambda(
        16,
        4,
        learning_rate=0.2,
        lambda_=0.8,
        trace_mode="accumulating",
        policy=ph.SoftmaxPolicy(
            num_actions=4,
            schedule=ph.PolicySchedule(initial=1.0, minimum=0.05, decay_rate=0.98),
            seed=11,
        ),
        seed=11,
    ).fit(gw, episodes=220, max_steps_per_episode=100)

    assert watkins_l.eligibility_traces.shape == (16, 4)
    assert np.mean(watkins_l.history["episode_returns"][-25:]) > 0.55
    assert "WatkinsQ(lambda=0.8" in watkins_l.explain(0)["summary"]

    # Verify learned greedy policy reaches the 6-step optimal return (1.0 - 5 * 0.04 = 0.80)
    s, _ = gw.reset()
    greedy_ret = 0.0
    for _ in range(20):
        res = gw.step(watkins_l.predict(s, deterministic=True))
        greedy_ret += res.reward
        s = res.observation
        if res.done:
            break
    assert np.isclose(greedy_ret, 0.80)


def test_prioritized_sweeping_maze_and_python_env() -> None:
    wall = [(1, 4), (2, 4), (3, 4), (4, 4), (5, 4), (6, 4)]
    maze = ph.GridWorld(
        8, 8, (0, 0), (7, 7), obstacles=wall, step_reward=-0.02, slip_prob=0.0, seed=5
    )
    sched = ph.EpsilonSchedule(initial_epsilon=0.15, min_epsilon=0.05, decay_rate=0.98)

    ps = ph.PrioritizedSweeping(
        64,
        4,
        planning_steps=25,
        priority_threshold=1e-4,
        learning_rate=0.25,
        schedule=sched,
        seed=21,
    ).fit(maze, episodes=20, max_steps_per_episode=300)

    assert np.mean(ps.history["episode_returns"][-5:]) > 0.6
    assert ps.observed_pair_count > 0
    assert ps.learned_model["known"].shape == (64, 4)

    exp = ps.explain(0)
    assert "PrioritizedSweeping" in exp["summary"]
    assert "queue_size" in exp

    # Custom pure-Python environment fallback check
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

    ps_py = ph.PrioritizedSweeping(3, 2, planning_steps=5, learning_rate=0.5, seed=3).fit(
        ChainEnv(), episodes=25, max_steps_per_episode=10
    )
    assert ps_py.predict(0) == 1
    assert ps_py.predict(1) == 1


def test_off_policy_monte_carlo_control() -> None:
    gw = ph.GridWorld(3, 3, (0, 0), (2, 2), slip_prob=0.0, seed=42)
    beh = ph.RandomPolicy(num_actions=4, seed=123)
    off_mc = ph.OffPolicyMonteCarloControl(9, 4, weighted=True, policy=beh, seed=123).fit(
        gw, episodes=1500, max_steps_per_episode=60
    )

    assert off_mc.weighted is True
    assert off_mc.cumulative_weights.shape == (9, 4)
    assert "OffPolicyMC" in off_mc.explain(0)["summary"]

    s, _ = gw.reset()
    greedy_ret = 0.0
    for _ in range(10):
        res = gw.step(off_mc.predict(s, deterministic=True))
        greedy_ret += res.reward
        s = res.observation
        if res.done:
            break
    assert np.isclose(greedy_ret, 0.88)

    # Pure-Python environment fallback check
    class TwoStepEnv(Environment):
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
            if self._s == 0:
                self._s = 1
                return StepResult(1, 1.0 if action == 1 else -1.0, False, False, {})
            return StepResult(1, 5.0 if action == 0 else 0.0, True, False, {})

    off_py = ph.OffPolicyMonteCarloControl(
        2, 2, policy=ph.RandomPolicy(num_actions=2, seed=7), seed=7
    ).fit(TwoStepEnv(), episodes=80, max_steps_per_episode=5)
    assert off_py.predict(0) == 1
    assert off_py.predict(1) == 0

