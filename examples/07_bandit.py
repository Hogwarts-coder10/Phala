# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 V SS Karthik

"""Multi-armed bandit with a hand-written epsilon-greedy loop on Phala's Environment API."""
import numpy as np
from phala.env import MultiArmedBandit

env = MultiArmedBandit(arm_means=[0.1, 0.5, 0.9, 0.3], reward_stddev=1.0, seed=0)
print("Best arm:", env.optimal_action, "| optimal value:", env.optimal_value)

# Simple epsilon-greedy written by hand against Phala's Environment API
rng = np.random.default_rng(0)
Q, N = np.zeros(4), np.zeros(4)
env.reset()
total = 0.0
for t in range(3000):
    a = int(rng.integers(4)) if rng.random() < 0.1 else int(np.argmax(Q))
    res = env.step(a)
    N[a] += 1
    Q[a] += (res.reward - Q[a]) / N[a]
    total += res.reward
print("Estimated arm values:", np.round(Q, 2))
print("Pull counts         :", N.astype(int))
print("Avg reward          :", round(total / 3000, 3))
