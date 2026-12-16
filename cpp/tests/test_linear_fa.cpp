// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 V SS Karthik

#include <gtest/gtest.h>
#include <memory>
#include <numeric>

#include "phala/agents/linear_agents.hpp"
#include "phala/env/continuous.hpp"
#include "phala/features/linear_features.hpp"

using namespace phala;

TEST(M10ContinuousEnv, CartPoleAndMountainCarDynamics) {
  env::CartPole cp(500, 42);
  auto s0 = cp.reset();
  ASSERT_EQ(s0.size(), 4u);
  for (Scalar v : s0) {
    EXPECT_GE(v, -0.05);
    EXPECT_LE(v, 0.05);
  }
  auto out = cp.step(1);
  EXPECT_DOUBLE_EQ(out.reward, 1.0);
  EXPECT_FALSE(out.done());

  env::MountainCar mc(200, 42);
  auto m0 = mc.reset();
  ASSERT_EQ(m0.size(), 2u);
  EXPECT_GE(m0[0], -0.6);
  EXPECT_LE(m0[0], -0.4);
  EXPECT_DOUBLE_EQ(m0[1], 0.0);
  auto m_out = mc.step(2);
  EXPECT_DOUBLE_EQ(m_out.reward, -1.0);
}

TEST(M10Features, TileCodingAndRBFFeatures) {
  features::TileCoding tc({-1.2, -0.07}, {0.6, 0.07}, {8, 8}, 8);
  EXPECT_EQ(tc.num_features(), 512);
  const std::vector<Scalar> st{-0.5, 0.02};
  std::vector<usize> active;
  tc.active_tiles(st, active);
  EXPECT_EQ(active.size(), 8u);

  features::RBFFeatures rbf({-1.2, -0.07}, {0.6, 0.07}, {5, 5}, 0.25, true);
  EXPECT_EQ(rbf.num_features(), 26);
  auto phi = rbf.transform(st);
  EXPECT_EQ(phi.size(), 26u);
  EXPECT_DOUBLE_EQ(phi.back(), 1.0); // bias feature
}

TEST(M10LinearFA, SemiGradientSarsaLambdaSolvesMountainCar) {
  env::MountainCar mc(200, 7);
  auto tc = std::make_shared<features::TileCoding>(mc.low(), mc.high(),
                                                   std::vector<i64>{8, 8}, 8);

  agents::EpsilonSchedule sched{
      .initial_epsilon = 0.0,
      .min_epsilon = 0.0,
      .decay_rate = 1.0,
  };
  // Optimistic zero weights + alpha = 0.5 / 8 tilings solves MountainCar
  // rapidly
  agents::SemiGradientSarsaLambdaAgent agent(
      tc, 3, /*learning_rate=*/0.5 / 8.0, /*discount_factor=*/1.0,
      /*lambda=*/0.9, agents::TraceMode::Replacing, sched, /*seed=*/42);

  agent.fit(mc, /*episodes=*/120, /*max_steps_per_episode=*/200);

  const auto &rets = agent.history().episode_returns;
  ASSERT_EQ(rets.size(), 120u);
  const Scalar last20_avg =
      std::accumulate(rets.end() - 20, rets.end(), 0.0) / 20.0;
  // Random policy gets -200.0; solved MountainCar reaches goal in ~110-150
  // steps
  EXPECT_GT(last20_avg, -160.0);

  const auto exp = agent.explain_state(mc.reset());
  EXPECT_EQ(exp.active_feature_count, 8);
  EXPECT_EQ(exp.actions.size(), 3u);
}
