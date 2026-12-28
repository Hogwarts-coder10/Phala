# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 V SS Karthik

from phala.agents.base import BaseTabularAgent, EpsilonSchedule
from phala.agents.linear import SemiGradientSarsaLambda
from phala.agents.planning import DynaQ, NStepSARSA, PrioritizedSweeping
from phala.agents.tabular import (
    DoubleQLearning,
    ExpectedSARSA,
    MonteCarloControl,
    OffPolicyMonteCarloControl,
    QLearning,
    SARSA,
)
from phala.agents.traces import SARSALambda, WatkinsQLambda
from phala.agents.dqn import DQN, DQNConfig, DoubleDQN, DuelingDQN
from phala.agents.reinforce import REINFORCE, REINFORCEConfig
from phala.agents.actor_critic import A2C, A2CConfig, compute_gae
from phala.agents.ppo import PPO, PPOConfig

__all__ = [
    "BaseTabularAgent",
    "DoubleQLearning",
    "DynaQ",
    "EpsilonSchedule",
    "ExpectedSARSA",
    "MonteCarloControl",
    "NStepSARSA",
    "OffPolicyMonteCarloControl",
    "PrioritizedSweeping",
    "QLearning",
    "SARSA",
    "SARSALambda",
    "SemiGradientSarsaLambda",
    "WatkinsQLambda",
    "DQN",
    "DQNConfig",
    "DoubleDQN",
    "DuelingDQN",
    "REINFORCE",
    "REINFORCEConfig",
    "A2C",
    "A2CConfig",
    "compute_gae",
    "PPOConfig",
    "PPO"
]
