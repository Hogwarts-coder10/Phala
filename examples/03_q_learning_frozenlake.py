# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 V SS Karthik

"""Train Q-Learning on FrozenLake and evaluate the greedy policy."""
import numpy as np
from phala.agents import QLearning, EpsilonSchedule
from phala.env import FrozenLake

sched = EpsilonSchedule(initial_epsilon=1.0, min_epsilon=0.05, decay_rate=0.999)
agent = QLearning(16, 4, learning_rate=0.1, discount_factor=0.99, schedule=sched, seed=0)
agent.fit(FrozenLake(is_slippery=False, seed=1), episodes=2000, max_steps_per_episode=100)

returns = agent.history["episode_returns"]
print("Avg return, first 100 eps:", np.mean(returns[:100]))
print("Avg return, last 100 eps :", np.mean(returns[-100:]))

# Greedy evaluation with the learned policy
env = FrozenLake(is_slippery=False, seed=123)
wins = 0
for _ in range(100):
    s, _ = env.reset()
    for _ in range(100):
        res = env.step(agent.predict(s, deterministic=True))
        s = res.observation if hasattr(res, "observation") else res[0]
        if res.terminated or res.truncated:
            wins += res.reward > 0
            break
print("Greedy success rate:", wins / 100)
print("Learned policy (0=U,1=R,2=D,3=L):")
print(agent.policy.reshape(4, 4))
