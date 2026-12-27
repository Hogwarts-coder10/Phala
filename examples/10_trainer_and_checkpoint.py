# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 V SS Karthik

"""MEDIUM: Train with callbacks, save the agent, reload it and check it matches."""
import tempfile

import numpy as np
from phala.agents import EpsilonSchedule, QLearning
from phala.env import GridWorld
from phala.evaluation import EvalConfig, evaluate_policy
from phala.training import (EarlyStoppingCallback, Trainer, TrainerConfig,
                            load_checkpoint, save_checkpoint)
from phala.visualization import format_policy_grid


def make_env():
    return GridWorld(5, 5, (0, 0), (4, 4), obstacles=[(1, 1), (2, 3)], pits=[(3, 1)],
                     step_reward=-0.04, slip_prob=0.0, seed=42)


def make_agent():
    return QLearning(25, 4, learning_rate=0.3, discount_factor=0.99,
                     schedule=EpsilonSchedule(1.0, 0.05, 0.98), seed=1)


agent = make_agent()
trainer = Trainer(
    config=TrainerConfig(total_episodes=1000, chunk_size=25, max_steps_per_episode=200),
    callbacks=[EarlyStoppingCallback(target_return=0.6, window=25, min_episodes=50)],
)
result = trainer.train(agent, make_env())
print(f"Episodes: {result.episodes_completed}, stopped early: {result.stopped_early}")

metrics = evaluate_policy(agent, make_env(), EvalConfig(episodes=10))
print(f"Greedy mean return: {metrics.mean_return:.3f}")
print(format_policy_grid(agent.q_table, 5, 5, obstacles=[(1, 1), (2, 3)], goal=(4, 4)))

with tempfile.TemporaryDirectory() as tmp:
    save_checkpoint(agent, tmp)
    restored = make_agent()
    load_checkpoint(restored, tmp)
    print("Restored Q-table identical:", np.array_equal(agent.q_table, restored.q_table))
