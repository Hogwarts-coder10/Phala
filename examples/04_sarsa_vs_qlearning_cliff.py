# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 V SS Karthik

"""Classic experiment: SARSA takes the safe path, Q-Learning hugs the cliff."""
import numpy as np
from phala.agents import SARSA, QLearning, EpsilonSchedule
from phala.env import CliffWalking

sched = EpsilonSchedule(initial_epsilon=0.1, min_epsilon=0.1, decay_rate=1.0)
kw = dict(learning_rate=0.3, discount_factor=1.0, schedule=sched, seed=99)

sarsa = SARSA(48, 4, **kw).fit(CliffWalking(seed=7), episodes=600, max_steps_per_episode=300)
qlearn = QLearning(48, 4, **kw).fit(CliffWalking(seed=7), episodes=600, max_steps_per_episode=300)

print("SARSA      last-100 avg return:", round(float(np.mean(sarsa.history["episode_returns"][-100:])), 2))
print("Q-Learning last-100 avg return:", round(float(np.mean(qlearn.history["episode_returns"][-100:])), 2))
print("\nSARSA diagnostic @ state 24:", sarsa.explain(24)["summary"])
