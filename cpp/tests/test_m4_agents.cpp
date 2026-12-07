// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 V SS Karthik

#include <gtest/gtest.h>

#include <numeric>
#include <vector>

#include "phala/agents/tabular_agents.hpp"
#include "phala/env/classic.hpp"

using namespace phala;

TEST(M4AgentsTest, QLearningSolvesDeterministicGridWorld) {
  env::GridWorld gw(4, 4, {0, 0}, {3, 3}, {{1, 1}}, {}, -0.04, 1.0, -1.0, 0.0,
                    100, 42ULL);
  agents::EpsilonSchedule sched{
      .initial_epsilon = 1.0,
      .min_epsilon = 0.05,
      .decay_rate = 0.99,
      .mode = agents::DecayMode::Exponential,
      .decay_steps = 500,
  };

  agents::QLearningAgent agent(gw.num_states(), gw.num_actions(), 0.2, 0.99,
                               sched, 123ULL);
  agent.fit(gw, 400, 100);

  ASSERT_EQ(agent.history().episode_returns.size(), 400U);
  // Late episodes should consistently reach the goal (+1.0 - 5 * 0.04 = 0.80)
  Scalar late_avg = 0.0;
  for (usize i = 350; i < 400; ++i) {
    late_avg += agent.history().episode_returns[i];
  }
  late_avg /= 50.0;
  EXPECT_GT(late_avg, 0.70);

  const auto exp = agent.explain_state(0);
  EXPECT_EQ(exp.state, 0);
  EXPECT_GT(exp.total_visits, 0);
  ASSERT_EQ(exp.actions.size(), 4U);
  EXPECT_NEAR(exp.actions[static_cast<usize>(exp.greedy_action)].advantage, 0.0,
              1e-12);
}

TEST(M4AgentsTest, SarsaVsQLearningOnCliffWalking) {
  env::CliffWalking env_sarsa(300, 7ULL);
  env::CliffWalking env_q(300, 7ULL);

  agents::EpsilonSchedule fixed_eps{
      .initial_epsilon = 0.1,
      .min_epsilon = 0.1,
      .decay_rate = 1.0,
      .mode = agents::DecayMode::Exponential,
      .decay_steps = 500,
  };

  agents::SarsaAgent sarsa(48, 4, 0.3, 1.0, fixed_eps, 99ULL);
  agents::QLearningAgent qlearn(48, 4, 0.3, 1.0, fixed_eps, 99ULL);

  sarsa.fit(env_sarsa, 600, 300);
  qlearn.fit(env_q, 600, 300);

  // During epsilon=0.1 exploration, on-policy SARSA achieves much higher
  // average return than Q-Learning
  Scalar sarsa_late = 0.0;
  Scalar q_late = 0.0;
  for (usize i = 450; i < 600; ++i) {
    sarsa_late += sarsa.history().episode_returns[i];
    q_late += qlearn.history().episode_returns[i];
  }
  sarsa_late /= 150.0;
  q_late /= 150.0;

  EXPECT_GT(sarsa_late, -35.0);
  EXPECT_GT(sarsa_late, q_late);
}

TEST(M4AgentsTest, MonteCarloExpectedSarsaAndDoubleQLearning) {
  env::GridWorld gw(3, 3, {0, 0}, {2, 2}, {}, {}, -0.05, 1.0, -1.0, 0.0, 50,
                    11ULL);
  agents::EpsilonSchedule sched{
      .initial_epsilon = 1.0,
      .min_epsilon = 0.05,
      .decay_rate = 0.985,
      .mode = agents::DecayMode::Exponential,
      .decay_steps = 300,
  };

  agents::MonteCarloAgent mc(9, 4, 0.99, true, -1.0, sched, 10ULL);
  mc.fit(gw, 350, 50);
  EXPECT_GT(mc.history().episode_returns.back(), 0.5);

  agents::ExpectedSarsaAgent esarsa(9, 4, 0.25, 0.99, sched, 20ULL);
  esarsa.fit(gw, 350, 50);
  EXPECT_GT(esarsa.history().episode_returns.back(), 0.5);

  agents::DoubleQLearningAgent dbl_q(9, 4, 0.25, 0.99, sched, 30ULL);
  dbl_q.fit(gw, 350, 50);
  EXPECT_GT(dbl_q.history().episode_returns.back(), 0.5);
  const auto exp = dbl_q.explain_state(0);
  EXPECT_EQ(exp.actions.size(), 4U);
}
