// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 V SS Karthik

#include <gtest/gtest.h>

#include <numeric>
#include <vector>

#include "phala/agents/planning_agents.hpp"
#include "phala/agents/tabular_agents.hpp"
#include "phala/env/classic.hpp"

using namespace phala;

TEST(M5PlanningTest, OneStepNStepSarsaMatchesSarsaExactly) {
  env::GridWorld gw1(4, 4, {0, 0}, {3, 3}, {{1, 1}}, {}, -0.04, 1.0, -1.0, 0.0,
                     80, 42ULL);
  env::GridWorld gw2(4, 4, {0, 0}, {3, 3}, {{1, 1}}, {}, -0.04, 1.0, -1.0, 0.0,
                     80, 42ULL);

  agents::EpsilonSchedule sched{
      .initial_epsilon = 0.5,
      .min_epsilon = 0.05,
      .decay_rate = 0.99,
      .mode = agents::DecayMode::Exponential,
      .decay_steps = 500,
  };

  agents::SarsaAgent sarsa1(16, 4, 0.15, 0.99, sched, 99ULL);
  agents::NStepSarsaAgent nstep1(16, 4, 1, 0.15, 0.99, sched, 99ULL);

  sarsa1.fit(gw1, 120, 80);
  nstep1.fit(gw2, 120, 80);

  ASSERT_EQ(sarsa1.q_table().size(), nstep1.q_table().size());
  for (usize i = 0; i < sarsa1.q_table().size(); ++i) {
    EXPECT_NEAR(sarsa1.q_table()[i], nstep1.q_table()[i], 1e-12)
        << "Mismatch at index " << i;
  }
  for (usize ep = 0; ep < 120; ++ep) {
    EXPECT_NEAR(sarsa1.history().episode_returns[ep],
                nstep1.history().episode_returns[ep], 1e-12);
  }
}

TEST(M5PlanningTest, FourStepSarsaPropagatesRewardAndFlushesTail) {
  env::GridWorld gw(4, 4, {0, 0}, {3, 3}, {{1, 1}}, {}, -0.04, 1.0, -1.0, 0.0,
                    100, 12ULL);
  agents::EpsilonSchedule sched{
      .initial_epsilon = 1.0,
      .min_epsilon = 0.05,
      .decay_rate = 0.985,
      .mode = agents::DecayMode::Exponential,
      .decay_steps = 400,
  };

  agents::NStepSarsaAgent agent(16, 4, 4, 0.2, 0.99, sched, 77ULL);
  agent.fit(gw, 300, 100);

  Scalar late_avg = 0.0;
  for (usize i = 250; i < 300; ++i) {
    late_avg += agent.history().episode_returns[i];
  }
  late_avg /= 50.0;
  EXPECT_GT(late_avg, 0.70);
}

TEST(M5PlanningTest, DynaQAcceleratesConvergenceAndExplainsModel) {
  const std::vector<std::pair<i64, i64>> wall = {{1, 4}, {2, 4}, {3, 4},
                                                 {4, 4}, {5, 4}, {6, 4}};
  env::GridWorld gw_no_plan(8, 8, {0, 0}, {7, 7}, wall, {}, -0.02, 1.0, -1.0,
                            0.0, 250, 5ULL);
  env::GridWorld gw_plan(8, 8, {0, 0}, {7, 7}, wall, {}, -0.02, 1.0, -1.0, 0.0,
                         250, 5ULL);

  agents::EpsilonSchedule fixed_eps{
      .initial_epsilon = 0.1,
      .min_epsilon = 0.1,
      .decay_rate = 1.0,
      .mode = agents::DecayMode::Exponential,
      .decay_steps = 500,
  };

  agents::DynaQAgent dyna_0(64, 4, 0, 0.25, 0.99, fixed_eps, 21ULL);
  agents::DynaQAgent dyna_25(64, 4, 25, 0.25, 0.99, fixed_eps, 21ULL);

  // Over 15 real episodes on an 8x8 maze, 25 planning sweeps/step solves the
  // maze while 0 planning does not
  dyna_0.fit(gw_no_plan, 15, 250);
  dyna_25.fit(gw_plan, 15, 250);

  Scalar avg_0 = 0.0;
  Scalar avg_25 = 0.0;
  for (usize i = 5; i < 15; ++i) {
    avg_0 += dyna_0.history().episode_returns[i];
    avg_25 += dyna_25.history().episode_returns[i];
  }
  avg_0 /= 10.0;
  avg_25 /= 10.0;

  EXPECT_GT(avg_25, 0.40);
  EXPECT_GT(avg_25, avg_0 + 0.50);

  const auto exp = dyna_25.explain_dyna_state(0);
  ASSERT_EQ(exp.model_predictions.size(), 4U);
  EXPECT_GT(dyna_25.observed_pair_count(), 15U);
  EXPECT_NE(exp.base.summary.find("Learned model coverage:"),
            std::string::npos);
}
