# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 V SS Karthik

"""Define your own tiny MDP from raw arrays, solve it exactly, then learn it from samples."""
import numpy as np
from phala.env import TabularMDP, MdpEnvironment
from phala.dp import ValueIteration
from phala.agents import QLearning, EpsilonSchedule

# 3 states (0,1,2), 2 actions. State 2 is terminal. P has shape (S, A, S).
P = np.zeros((3, 2, 3))
P[0, 0] = [0.9, 0.1, 0.0]   # state 0, "wait"
P[0, 1] = [0.0, 1.0, 0.0]   # state 0, "go"
P[1, 0] = [0.0, 0.8, 0.2]
P[1, 1] = [0.0, 0.0, 1.0]
P[2, :] = [0.0, 0.0, 1.0]
R = np.zeros((3, 2, 3))
R[1, 1, 2] = 10.0           # reward for finishing
R[0, 1, 1] = -1.0           # cost of moving

mdp = TabularMDP(3, 2, P, R, terminal_states=[2], discount_factor=0.95)
vi = ValueIteration().solve(mdp)
print("Optimal V:", np.round(vi.values, 3))
print("Optimal policy:", vi.policy)

agent = QLearning(3, 2, learning_rate=0.2, discount_factor=0.95,
                  schedule=EpsilonSchedule(1.0, 0.05, 0.995), seed=0)
agent.fit(MdpEnvironment(mdp, seed=1), episodes=1500, max_steps_per_episode=50)
print("Q-Learning policy:", agent.policy)
