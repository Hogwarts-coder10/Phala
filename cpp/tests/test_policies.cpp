// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 V SS Karthik

#include <gtest/gtest.h>

#include <array>
#include <cmath>
#include <limits>
#include <numeric>
#include <vector>

#include "phala/policies/policy.hpp"

using namespace phala::policies;
using phala::ActionId;
using phala::Scalar;

TEST(PoliciesTest, ValidationAndErrorHandling) {
  EXPECT_THROW(RandomPolicy(0), std::invalid_argument);
  EXPECT_THROW(GreedyPolicy(-2), std::invalid_argument);
  EXPECT_THROW(EpsilonGreedyPolicy(3, -0.1), std::invalid_argument);
  EXPECT_THROW(EpsilonGreedyPolicy(3, 1.2), std::invalid_argument);
  EXPECT_THROW(SoftmaxPolicy(3, 0.0), std::invalid_argument);
  EXPECT_THROW(SoftmaxPolicy(3, -1.0), std::invalid_argument);

  GreedyPolicy policy(3, 42);
  std::array<Scalar, 2> wrong_size{1.0, 2.0};
  EXPECT_THROW((void)policy.select_action(wrong_size), std::invalid_argument);

  std::array<Scalar, 3> nan_q{1.0, std::numeric_limits<Scalar>::quiet_NaN(),
                              0.0};
  EXPECT_THROW((void)policy.select_action(nan_q), std::invalid_argument);
}

TEST(PoliciesTest, RandomPolicyUniformAndReproducible) {
  RandomPolicy p1(4, 123);
  RandomPolicy p2(4, 123);

  std::array<Scalar, 4> q{10.0, 0.0, -5.0, 2.0};
  const auto probs = p1.action_probs(q);
  for (Scalar prob : probs) {
    EXPECT_NEAR(prob, 0.25, 1e-12);
  }

  for (int i = 0; i < 100; ++i) {
    EXPECT_EQ(p1.select_action(q), p2.select_action(q));
  }
}

TEST(PoliciesTest, GreedyPolicyTieBreaking) {
  GreedyPolicy policy(4, 7);
  std::array<Scalar, 4> q{1.0, 5.0, 5.0, 2.0};

  const auto probs = policy.action_probs(q);
  EXPECT_NEAR(probs[0], 0.0, 1e-12);
  EXPECT_NEAR(probs[1], 0.5, 1e-12);
  EXPECT_NEAR(probs[2], 0.5, 1e-12);
  EXPECT_NEAR(probs[3], 0.0, 1e-12);

  std::array<int, 4> counts{0, 0, 0, 0};
  for (int i = 0; i < 1000; ++i) {
    const ActionId a = policy.select_action(q);
    ASSERT_GE(a, 0);
    ASSERT_LT(a, 4);
    counts[static_cast<std::size_t>(a)]++;
  }
  EXPECT_EQ(counts[0], 0);
  EXPECT_EQ(counts[3], 0);
  EXPECT_GT(counts[1], 400);
  EXPECT_GT(counts[2], 400);
}

TEST(PoliciesTest, EpsilonGreedyProbabilitiesAndScheduleDecay) {
  ParameterSchedule sched{0.4, 0.1, 0.5, PolicyDecayMode::Linear, 3};
  EpsilonGreedyPolicy policy(4, sched, 99);
  std::array<Scalar, 4> q{0.0, 2.0, 0.0, 0.0};

  // Episode 0: eps = 0.4 -> greedy gets 0.6 + 0.1 = 0.7, others get 0.1
  const auto probs0 = policy.action_probs(q);
  EXPECT_NEAR(probs0[1], 0.7, 1e-12);
  EXPECT_NEAR(probs0[0], 0.1, 1e-12);

  // Advance 3 episodes -> eps = 0.1 -> greedy gets 0.9 + 0.025 = 0.925
  policy.on_episode_end();
  policy.on_episode_end();
  policy.on_episode_end();
  EXPECT_NEAR(policy.epsilon(), 0.1, 1e-12);
  const auto probs3 = policy.action_probs(q);
  EXPECT_NEAR(probs3[1], 0.925, 1e-12);

  policy.reset();
  EXPECT_EQ(policy.episode_count(), 0);
  EXPECT_NEAR(policy.epsilon(), 0.4, 1e-12);
}

TEST(PoliciesTest, SoftmaxNumericalStabilityAndTemperatureLimits) {
  SoftmaxPolicy policy(3, 0.5, 42);
  std::array<Scalar, 3> extreme_q{1000.0, 1001.0, 999.0};

  const auto probs = policy.action_probs(extreme_q);
  const Scalar sum = std::accumulate(probs.begin(), probs.end(), 0.0);
  EXPECT_NEAR(sum, 1.0, 1e-12);
  EXPECT_GT(probs[1], probs[0]);
  EXPECT_GT(probs[0], probs[2]);

  // High temperature -> approaches uniform distribution
  SoftmaxPolicy hot(3, 1e6, 42);
  const auto hot_probs = hot.action_probs(extreme_q);
  for (Scalar p : hot_probs) {
    EXPECT_NEAR(p, 1.0 / 3.0, 1e-4);
  }
}
