// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 V SS Karthik

#include <gtest/gtest.h>

#include <cmath>
#include <memory>
#include <numeric>
#include <stdexcept>
#include <vector>

#include "phala/agents/planning_agents.hpp"
#include "phala/agents/tabular_agents.hpp"
#include "phala/agents/trace_agents.hpp"
#include "phala/env/classic.hpp"
#include "phala/policies/policy.hpp"

namespace {

using namespace phala;
using namespace phala::agents;
using namespace phala::env;

TEST(M8TracesPlanning, SarsaLambdaCreditAssignmentAndReplacingBounds) {
  SarsaLambdaAgent acc_agent(3, 2, /*learning_rate=*/0.5,
                             /*discount_factor=*/0.9,
                             /*lambda=*/0.8, TraceMode::Accumulating);

  acc_agent.update_step(0, 0, 0.0, 1, 0, StepFlags{false, false});
  EXPECT_NEAR(acc_agent.eligibility_traces()[0], 0.9 * 0.8, 1e-12);
  EXPECT_EQ(acc_agent.active_trace_count(), 1u);

  acc_agent.update_step(1, 0, 10.0, 2, 0, StepFlags{true, false});
  EXPECT_NEAR(acc_agent.q_table()[1 * 2 + 0], 5.0, 1e-12);
  EXPECT_NEAR(acc_agent.q_table()[0 * 2 + 0], 3.6, 1e-12);
  EXPECT_EQ(acc_agent.active_trace_count(), 0u);

  SarsaLambdaAgent rep_agent(2, 1, 0.2, 0.9, 0.9, TraceMode::Replacing);
  rep_agent.update_step(0, 0, 0.0, 0, 0, StepFlags{false, false});
  rep_agent.update_step(0, 0, 0.0, 0, 0, StepFlags{false, false});
  EXPECT_NEAR(rep_agent.eligibility_traces()[0], 0.81, 1e-12);
}

TEST(M8TracesPlanning, WatkinsQLambdaCutsTracesOnExploratoryAction) {
  WatkinsQLambdaAgent agent(3, 2, /*learning_rate=*/0.5,
                            /*discount_factor=*/0.9,
                            /*lambda=*/0.9, TraceMode::Accumulating);

  agent.update_step(1, 0, 4.0, 2, 0, StepFlags{true, false});
  EXPECT_GT(agent.q_table()[1 * 2 + 0], 1.0);

  agent.update_step(0, 0, 0.0, 1, 1, StepFlags{false, false});
  EXPECT_EQ(agent.active_trace_count(), 0u);
  EXPECT_NEAR(agent.eligibility_traces()[0], 0.0, 1e-12);
}

TEST(M8TracesPlanning, SarsaLambdaAndWatkinsSolveGridWorld) {
  GridWorld gw(4, 4, {0, 0}, {3, 3}, {{1, 1}}, {}, -0.04, 1.0, -1.0, 0.0, 100,
               42);
  EpsilonSchedule sched{1.0, 0.05, 0.98, DecayMode::Exponential, 1000};

  SarsaLambdaAgent sarsa_l(16, 4, 0.2, 0.99, 0.8, TraceMode::Replacing, sched,
                           7);
  sarsa_l.fit(gw, 250, 100);
  const auto &ret1 = sarsa_l.history().episode_returns;
  const Scalar avg1 = std::accumulate(ret1.end() - 30, ret1.end(), 0.0) / 30.0;
  EXPECT_GT(avg1, 0.65);

  WatkinsQLambdaAgent watkins_l(16, 4, 0.2, 0.99, 0.8, TraceMode::Replacing,
                                sched, 11);
  watkins_l.fit(gw, 250, 100);
  const auto &ret2 = watkins_l.history().episode_returns;
  const Scalar avg2 = std::accumulate(ret2.end() - 30, ret2.end(), 0.0) / 30.0;
  EXPECT_GT(avg2, 0.65);
}

TEST(M8TracesPlanning, PrioritizedSweepingPropagatesGoalBackwardsInOneStep) {
  PrioritizedSweepingAgent ps(4, 1, /*planning_steps=*/10,
                              /*priority_threshold=*/1e-5,
                              /*learning_rate=*/1.0, /*discount_factor=*/0.9);

  ps.update_step(0, 0, 0.0, 1, StepFlags{false, false});
  ps.update_step(1, 0, 0.0, 2, StepFlags{false, false});
  EXPECT_NEAR(ps.q_table()[0], 0.0, 1e-12);

  ps.update_step(2, 0, 10.0, 3, StepFlags{true, false});
  EXPECT_NEAR(ps.q_table()[2], 10.0, 1e-12);
  EXPECT_NEAR(ps.q_table()[1], 9.0, 1e-12);
  EXPECT_NEAR(ps.q_table()[0], 8.1, 1e-12);
  EXPECT_EQ(ps.queue_size(), 0u);
}

TEST(M8TracesPlanning, PrioritizedSweepingSolvesMazeRapidly) {
  std::vector<std::pair<i64, i64>> wall = {{1, 4}, {2, 4}, {3, 4},
                                           {4, 4}, {5, 4}, {6, 4}};
  GridWorld maze(8, 8, {0, 0}, {7, 7}, wall, {}, -0.02, 1.0, -1.0, 0.0, 300, 5);
  EpsilonSchedule sched{0.15, 0.05, 0.98, DecayMode::Exponential, 1000};

  PrioritizedSweepingAgent ps(64, 4, 25, 1e-4, 0.25, 0.99, sched, 21);
  ps.fit(maze, 20, 300);

  const auto &rets = ps.history().episode_returns;
  const Scalar last5 = std::accumulate(rets.end() - 5, rets.end(), 0.0) / 5.0;
  EXPECT_GT(last5, 0.6);

  const auto exp = ps.explain_dyna_state(0);
  EXPECT_NE(exp.base.summary.find("PrioritizedSweeping"), std::string::npos);
}

TEST(M8TracesPlanning, OffPolicyMonteCarloImportanceSamplingAndCutoff) {
  auto random_beh = std::make_shared<policies::RandomPolicy>(2, 99);
  OffPolicyMonteCarloAgent agent(3, 2, /*discount_factor=*/0.9,
                                 /*weighted=*/true, EpsilonSchedule{}, 99,
                                 random_beh);

  const std::vector<DiscreteTransition> traj = {
      DiscreteTransition{0, 1, 0.0, 1, StepFlags{false, false}},
      DiscreteTransition{1, 0, 10.0, 2, StepFlags{true, false}},
  };
  agent.update_episode(traj);

  EXPECT_NEAR(agent.q_table()[1 * 2 + 0], 10.0, 1e-12);
  EXPECT_NEAR(agent.cumulative_weights()[1 * 2 + 0], 1.0, 1e-12);
  EXPECT_NEAR(agent.q_table()[0 * 2 + 1], 9.0, 1e-12);
  EXPECT_NEAR(agent.cumulative_weights()[0 * 2 + 1], 2.0, 1e-12);

  // Sweep cuts off at t=1 when A_1 != greedy_action(S_1)
  const std::vector<DiscreteTransition> off_traj = {
      DiscreteTransition{0, 0, 5.0, 1, StepFlags{false, false}},
      DiscreteTransition{1, 1, -1.0, 2, StepFlags{true, false}},
  };
  agent.update_episode(off_traj);
  EXPECT_NEAR(agent.q_table()[0 * 2 + 0], 0.0, 1e-12);
  EXPECT_NEAR(agent.cumulative_weights()[0 * 2 + 0], 0.0, 1e-12);

  // Zero-coverage behavior policy throws domain_error
  auto greedy_beh = std::make_shared<policies::GreedyPolicy>(2, 1);
  OffPolicyMonteCarloAgent bad_cov(2, 2, 0.9, true, EpsilonSchedule{}, 1,
                                   greedy_beh);
  const std::vector<DiscreteTransition> init_traj = {
      DiscreteTransition{0, 0, 1.0, 1, StepFlags{true, false}},
  };
  bad_cov.update_episode(init_traj);

  const std::vector<DiscreteTransition> zero_cov_traj = {
      DiscreteTransition{0, 1, 5.0, 1, StepFlags{true, false}},
  };
  EXPECT_THROW(bad_cov.update_episode(zero_cov_traj), std::domain_error);
}

TEST(M8TracesPlanning, OffPolicyMonteCarloLearnsGridWorldFromRandomBehavior) {
  GridWorld gw(3, 3, {0, 0}, {2, 2}, {}, {}, -0.04, 1.0, -1.0, 0.0, 60, 42);
  auto random_beh = std::make_shared<policies::RandomPolicy>(4, 123);

  OffPolicyMonteCarloAgent agent(9, 4, 0.99, /*weighted=*/true,
                                 EpsilonSchedule{}, 123, random_beh);
  agent.fit(gw, 1500, 60);

  StateId s = gw.reset();
  Scalar greedy_ret = 0.0;
  for (int step = 0; step < 10; ++step) {
    const auto out = gw.step(agent.predict(s, /*deterministic=*/true));
    greedy_ret += out.reward;
    s = out.next_state;
    if (out.done()) {
      break;
    }
  }
  EXPECT_NEAR(greedy_ret, 0.88, 1e-9);
}

} // namespace
