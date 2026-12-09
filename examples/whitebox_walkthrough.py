# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 V SS Karthik

"""End-to-end walkthrough of Phala's C++20 RL solvers and white-box `explain()` diagnostics."""

from __future__ import annotations

import numpy as np

from phala.agents import DynaQ, EpsilonSchedule, NStepSARSA, QLearning, SARSA
from phala.dp import PolicyIteration, ValueIteration
from phala.env import CliffWalking, GridWorld

ACTION_NAMES = {0: "Up", 1: "Right", 2: "Down", 3: "Left"}


def section_1_exact_dp() -> None:
    print("=== 1. Exact Dynamic Programming & Bellman Decomposition (CliffWalking) ===")
    cliff = CliffWalking(seed=42)
    vi = ValueIteration(theta=1e-10).solve(cliff.mdp)
    pi = PolicyIteration(theta=1e-10).solve(cliff.mdp)

    assert np.allclose(vi.values, pi.values)
    # State 36 is bottom-left start (row=3, col=0)
    exp = vi.explain(36)
    print(f"Summary: {exp['summary']}")
    for act in exp["actions"]:
        name = ACTION_NAMES[act["action"]]
        print(
            f"  Action {act['action']} ({name:5s}): Q={act['q_value']:8.3f} | "
            f"Advantage={act['advantage']:8.3f} | Optimal={act['is_optimal']}"
        )
    print()


def section_2_sarsa_vs_qlearning() -> None:
    print("=== 2. On-Policy SARSA vs. Off-Policy Q-Learning (CliffWalking, eps=0.1) ===")
    sched = EpsilonSchedule(initial_epsilon=0.1, min_epsilon=0.1, decay_rate=1.0)
    sarsa = SARSA(48, 4, learning_rate=0.3, discount_factor=1.0, schedule=sched, seed=99).fit(
        CliffWalking(seed=7), episodes=600, max_steps_per_episode=300
    )
    qlearn = QLearning(48, 4, learning_rate=0.3, discount_factor=1.0, schedule=sched, seed=99).fit(
        CliffWalking(seed=7), episodes=600, max_steps_per_episode=300
    )

    print(f"SARSA      last-100 avg return: {np.mean(sarsa.history['episode_returns'][-100:]):7.2f} (safe upper path)")
    print(f"Q-Learning last-100 avg return: {np.mean(qlearn.history['episode_returns'][-100:]):7.2f} (cliff-edge path)")

    # Inspect state 24 (row=2, col=0 — one step above start)
    sarsa_exp = sarsa.explain(24)
    print(f"SARSA state 24 diagnostic: {sarsa_exp['summary']}")
    print()


def section_3_multistep_and_dyna_q() -> None:
    print("=== 3. Multi-Step n-Step SARSA & Dyna-Q World-Model Introspection ===")
    wall = [(1, 4), (2, 4), (3, 4), (4, 4), (5, 4), (6, 4)]
    sched = EpsilonSchedule(initial_epsilon=0.15, min_epsilon=0.05, decay_rate=0.98)

    nstep = NStepSARSA(64, 4, n_steps=4, learning_rate=0.25, discount_factor=0.99, schedule=sched, seed=11).fit(
        GridWorld(8, 8, (0, 0), (7, 7), obstacles=wall, step_reward=-0.02, slip_prob=0.0, seed=5),
        episodes=150,
        max_steps_per_episode=250,
    )
    dyna = DynaQ(64, 4, planning_steps=20, learning_rate=0.25, discount_factor=0.99, schedule=sched, seed=21).fit(
        GridWorld(8, 8, (0, 0), (7, 7), obstacles=wall, step_reward=-0.02, slip_prob=0.0, seed=5),
        episodes=25,
        max_steps_per_episode=250,
    )

    print(f"4-Step SARSA (150 eps) final-20 avg return: {np.mean(nstep.history['episode_returns'][-20:]):.3f}")
    print(f"Dyna-Q k=20  ( 25 eps) final-10 avg return: {np.mean(dyna.history['episode_returns'][-10:]):.3f}")

    exp = dyna.explain(0)
    print(f"Dyna-Q state 0 diagnostic: {exp['summary']}")
    for act in exp["actions"]:
        name = ACTION_NAMES[act["action"]]
        lm = act["learned_model"]
        print(
            f"  Action {act['action']} ({name:5s}): Q={act['q_value']:6.3f} | "
            f"Visits={act['visit_count']:3d} | Model={lm}"
        )


if __name__ == "__main__":
    section_1_exact_dp()
    section_2_sarsa_vs_qlearning()
    section_3_multistep_and_dyna_q()
