// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 V SS Karthik

#include <gtest/gtest.h>

#include <cmath>
#include <limits>
#include <vector>

#include "phala/core/types.hpp"
#include "phala/core/validation.hpp"
#include "phala/random/rng.hpp"

using namespace phala;

TEST(M1CoreTypesTest, FixedWidthAndDomainAliases) {
  static_assert(sizeof(u8) == 1);
  static_assert(sizeof(u16) == 2);
  static_assert(sizeof(u32) == 4);
  static_assert(sizeof(u64) == 8);
  static_assert(sizeof(i32) == 4);
  static_assert(sizeof(i64) == 8);
  static_assert(sizeof(f32) == 4);
  static_assert(sizeof(f64) == 8);

  StepFlags flags{};
  EXPECT_FALSE(flags.done());

  flags.terminated = true;
  EXPECT_TRUE(flags.done());

  StepFlags truncated_only{false, true};
  EXPECT_TRUE(truncated_only.done());

  DiscreteTransition tr{
      .state = 0,
      .action = 2,
      .reward = 1.5,
      .next_state = 1,
      .flags = {true, false},
  };
  EXPECT_TRUE(tr.done());
  EXPECT_EQ(tr.state, 0);
  EXPECT_EQ(tr.action, 2);
  EXPECT_DOUBLE_EQ(tr.reward, 1.5);
}

TEST(M1ValidationTest, FiniteAndRangeChecks) {
  EXPECT_NO_THROW(core::check_finite(0.0));
  EXPECT_THROW(core::check_finite(std::numeric_limits<f64>::quiet_NaN()),
               std::invalid_argument);
  EXPECT_THROW(core::check_finite(std::numeric_limits<f64>::infinity()),
               std::invalid_argument);

  EXPECT_NO_THROW(core::check_probability(0.0));
  EXPECT_NO_THROW(core::check_probability(1.0));
  EXPECT_THROW(core::check_probability(-0.01), std::invalid_argument);
  EXPECT_THROW(core::check_probability(1.01), std::invalid_argument);

  EXPECT_NO_THROW(core::check_discount_factor(0.99));
  EXPECT_THROW(core::check_discount_factor(-0.1), std::invalid_argument);
  EXPECT_THROW(core::check_discount_factor(1.1), std::invalid_argument);

  const std::vector<Scalar> valid_probs{0.2, 0.3, 0.5};
  EXPECT_NO_THROW(core::check_probability_distribution(valid_probs));

  const std::vector<Scalar> bad_sum{0.2, 0.3, 0.4};
  EXPECT_THROW(core::check_probability_distribution(bad_sum),
               std::invalid_argument);

  EXPECT_NO_THROW(core::check_index_bounds(0, 5));
  EXPECT_NO_THROW(core::check_index_bounds(4, 5));
  EXPECT_THROW(core::check_index_bounds(-1, 5), std::out_of_range);
  EXPECT_THROW(core::check_index_bounds(5, 5), std::out_of_range);
}

TEST(M1RngTest, DeterminismAndReseeding) {
  random::Rng a(12345ULL);
  random::Rng b(12345ULL);

  for (i32 i = 0; i < 50; ++i) {
    EXPECT_EQ(a.next_u64(), b.next_u64());
    EXPECT_DOUBLE_EQ(a.uniform_real(-5.0, 5.0), b.uniform_real(-5.0, 5.0));
    EXPECT_EQ(a.uniform_int(0, 100), b.uniform_int(0, 100));
  }

  a.seed(12345ULL);
  random::Rng fresh(12345ULL);
  EXPECT_EQ(a.next_u64(), fresh.next_u64());
}

TEST(M1RngTest, IndependentSpawnStreams) {
  random::Rng root1(42ULL);
  random::Rng env1 = root1.spawn();
  random::Rng agent1 = root1.spawn();

  random::Rng root2(42ULL);
  random::Rng env2 = root2.spawn();
  random::Rng agent2 = root2.spawn();

  // Advance env1 arbitrarily many times; agent1 must remain identical to agent2
  for (i32 i = 0; i < 1000; ++i) {
    (void)env1.next_u64();
  }

  for (i32 i = 0; i < 20; ++i) {
    EXPECT_EQ(agent1.next_u64(), agent2.next_u64());
  }
  EXPECT_NE(env2.next_u64(), agent2.next_u64());
}

TEST(M1RngTest, DistributionsAndInvalidInputs) {
  random::Rng rng(99ULL);

  for (i32 i = 0; i < 100; ++i) {
    const Scalar u = rng.uniform_real(2.0, 5.0);
    EXPECT_GE(u, 2.0);
    EXPECT_LT(u, 5.0);

    const i64 k = rng.uniform_int(-3, 3);
    EXPECT_GE(k, -3);
    EXPECT_LE(k, 3);
  }

  EXPECT_TRUE(rng.bernoulli(1.0));
  EXPECT_FALSE(rng.bernoulli(0.0));
  EXPECT_DOUBLE_EQ(rng.normal(3.5, 0.0), 3.5);

  const std::vector<Scalar> weights{0.0, 10.0, 0.0};
  EXPECT_EQ(rng.categorical(weights), 1U);

  EXPECT_THROW((void)rng.uniform_int(5, 2), std::invalid_argument);
  EXPECT_THROW((void)rng.uniform_real(3.0, 3.0), std::invalid_argument);
  EXPECT_THROW((void)rng.normal(0.0, -1.0), std::invalid_argument);
  EXPECT_THROW((void)rng.bernoulli(1.5), std::invalid_argument);

  const std::vector<Scalar> zero_weights{0.0, 0.0};
  EXPECT_THROW((void)rng.categorical(zero_weights), std::invalid_argument);
}
