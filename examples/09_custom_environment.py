# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 V SS Karthik

"""EASY-MEDIUM: Write your own environment in Python and train an agent on it.

A 7-cell corridor. Start in the middle; reaching the right end pays +1,
reaching the left end pays nothing.
"""
import numpy as np
from phala.agents import EpsilonSchedule, QLearning
from phala.core.types import StepResult
from phala.env import Discrete, Environment


class Corridor(Environment):
    def __init__(self, length=7):
        self.length = length
        self.pos = length // 2

    @property
    def observation_space(self):
        return Discrete(self.length)

    @property
    def action_space(self):
        return Discrete(2)  # 0 = left, 1 = right

    def reset(self, seed=None):
        self.pos = self.length // 2
        return self.pos, {}

    def step(self, action):
        self.pos += 1 if action == 1 else -1
        done = self.pos in (0, self.length - 1)
        reward = 1.0 if self.pos == self.length - 1 else 0.0
        return StepResult(self.pos, reward, terminated=done, truncated=False)


agent = QLearning(7, 2, learning_rate=0.2, discount_factor=0.9,
                  schedule=EpsilonSchedule(1.0, 0.3, 0.99), seed=0)
agent.fit(Corridor(), episodes=3000, max_steps_per_episode=100)

print("Greedy policy, cells 1-5:", ["<" if a == 0 else ">" for a in agent.policy[1:6]])
print("Q(s, right), cells 1-5  :", np.round(agent.q_table[1:6, 1], 3))
print("Expected (0.9^k)        :", np.round(0.9 ** np.arange(4, -1, -1), 3))
