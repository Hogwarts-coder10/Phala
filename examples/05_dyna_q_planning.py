# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 V SS Karthik

"""Dyna-Q learns faster per episode than plain Q-Learning by planning with a learned model."""
import numpy as np
from phala.agents import DynaQ, QLearning, EpsilonSchedule
from phala.env import GridWorld

def make_env():
    return GridWorld(8, 8, (0, 0), (7, 7),
                     obstacles=[(1,4),(2,4),(3,4),(4,4),(5,4),(6,4)],
                     step_reward=-0.02, seed=5)

sched = EpsilonSchedule(initial_epsilon=0.15, min_epsilon=0.05, decay_rate=0.98)
common = dict(learning_rate=0.25, discount_factor=0.99, schedule=sched, seed=21)

q    = QLearning(64, 4, **common).fit(make_env(), episodes=25, max_steps_per_episode=250)
dyna = DynaQ(64, 4, planning_steps=20, **common).fit(make_env(), episodes=25, max_steps_per_episode=250)

print("Q-Learning  final-10 avg return:", round(float(np.mean(q.history["episode_returns"][-10:])), 3))
print("Dyna-Q k=20 final-10 avg return:", round(float(np.mean(dyna.history["episode_returns"][-10:])), 3))
print("\nDyna-Q state 0:", dyna.explain(0)["summary"])
