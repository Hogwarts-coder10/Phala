// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 V SS Karthik

#include <gtest/gtest.h>

#include <cmath>
#include <vector>

#include "phala/env/classic.hpp"
#include "phala/env/space.hpp"
#include "phala/env/tabular_mdp.hpp"

using namespace phala;

TEST(M2SpaceTest, DiscreteAndBoxSpaces) {
  random::Rng rng(101ULL);

  env::DiscreteSpace disc(5);
  EXPECT_EQ(disc.n(), 5);
  EXPECT_TRUE(disc.contains(0));
  EXPECT_TRUE(disc.contains(4));
  EXPECT_FALSE(disc.contains(-1));
  EXPECT_FALSE(disc.contains(5));
  for (i32 i = 0; i < 30; ++i) {
    EXPECT_TRUE(disc.contains(disc.sample(rng)));
  }

  env::BoxSpace box({-1.0, 0.0}, {1.0, 5.0});
  EXPECT_EQ(box.size(), 2U);
  EXPECT_TRUE(box.contains(std::vector<Scalar>{0.0, 2.5}));
  EXPECT_FALSE(box.contains(std::vector<Scalar>{-1.5, 2.5}));
  EXPECT_FALSE(box.contains(std::vector<Scalar>{0.0}));
  for (i32 i = 0; i < 30; ++i) {
    const auto sample = box.sample(rng);
    EXPECT_TRUE(box.contains(sample));
  }
}

TEST(M2TabularMdpTest, ValidationAndBranches) {
  // 2-state, 2-action MDP: state 1 is terminal
  std::vector<Scalar> probs{
      0.2, 0.8, // s=0, a=0 -> s'=0 (0.2), s'=1 (0.8)
      1.0, 0.0, // s=0, a=1 -> s'=0 (1.0)
      0.0, 1.0, // s=1, a=0
      0.0, 1.0, // s=1, a=1
  };
  std::vector<Scalar> rewards{
      -1.0, 10.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0,
  };
  std::vector<u8> terminals{0, 1};

  env::TabularMDP mdp(2, 2, probs, rewards, terminals);
  EXPECT_EQ(mdp.num_states(), 2);
  EXPECT_EQ(mdp.num_actions(), 2);
  EXPECT_TRUE(mdp.is_terminal(1));
  EXPECT_DOUBLE_EQ(mdp.expected_reward(0, 0), 0.2 * (-1.0) + 0.8 * 10.0);

  const auto branches = mdp.branches(0, 0);
  ASSERT_EQ(branches.size(), 2U);
  EXPECT_EQ(branches[0].next_state, 0);
  EXPECT_DOUBLE_EQ(branches[0].probability, 0.2);
  EXPECT_EQ(branches[1].next_state, 1);
  EXPECT_DOUBLE_EQ(branches[1].probability, 0.8);

  // Invalid row sum must throw
  probs[0] = 0.5;
  EXPECT_THROW(env::TabularMDP(2, 2, probs, rewards, terminals),
               std::invalid_argument);
}

TEST(M2ClassicEnvTest, MultiArmedBandit) {
  env::MultiArmedBandit bandit({0.2, 1.5, -0.5}, 0.0, 7ULL);
  EXPECT_EQ(bandit.optimal_action(), 1);
  EXPECT_DOUBLE_EQ(bandit.optimal_value(), 1.5);
  EXPECT_EQ(bandit.reset(), 0);

  const auto out = bandit.step(1);
  EXPECT_EQ(out.next_state, 0);
  EXPECT_DOUBLE_EQ(out.reward, 1.5);
  EXPECT_FALSE(out.done());
}

TEST(M2ClassicEnvTest, GridWorldDeterministicPath) {
  env::GridWorld gw(3, 3, {0, 0}, {2, 2}, {{1, 1}}, {}, -0.1, 5.0, -5.0, 0.0,
                    50, 12ULL);
  EXPECT_EQ(gw.reset(), 0);

  // Move Right twice -> (0, 2), then Down twice -> (2, 2)
  auto o1 = gw.step(1); // Right -> (0, 1)
  EXPECT_EQ(o1.next_state, 1);
  EXPECT_FALSE(o1.done());

  auto o2 = gw.step(1); // Right -> (0, 2)
  EXPECT_EQ(o2.next_state, 2);

  auto o3 = gw.step(2); // Down -> (1, 2)
  EXPECT_EQ(o3.next_state, 5);

  auto o4 = gw.step(2); // Down -> (2, 2) Goal
  EXPECT_EQ(o4.next_state, 8);
  EXPECT_DOUBLE_EQ(o4.reward, 5.0);
  EXPECT_TRUE(o4.flags.terminated);
  EXPECT_FALSE(o4.flags.truncated);
}

TEST(M2ClassicEnvTest, FrozenLakeAndCliffWalking) {
  env::FrozenLake lake(false, 4, 100, 42ULL);
  EXPECT_EQ(lake.num_states(), 16);
  EXPECT_EQ(lake.num_actions(), 4);
  EXPECT_EQ(lake.reset(), 0);

  // Deterministic 4x4 FrozenLake optimal path: Down, Down, Right, Down, Right,
  // Right
  EXPECT_EQ(lake.step(2).next_state, 4);
  EXPECT_EQ(lake.step(2).next_state, 8);
  EXPECT_EQ(lake.step(1).next_state, 9);
  EXPECT_EQ(lake.step(2).next_state, 13);
  EXPECT_EQ(lake.step(1).next_state, 14);
  const auto goal = lake.step(1);
  EXPECT_EQ(goal.next_state, 15);
  EXPECT_DOUBLE_EQ(goal.reward, 1.0);
  EXPECT_TRUE(goal.flags.terminated);

  env::CliffWalking cliff(200, 42ULL);
  EXPECT_EQ(cliff.num_states(), 48);
  EXPECT_EQ(cliff.reset(), 36); // (3, 0)

  // Stepping Right from (3, 0) falls off cliff -> -100 reward and resets to 36
  // (non-terminal)
  const auto fell = cliff.step(1);
  EXPECT_EQ(fell.next_state, 36);
  EXPECT_DOUBLE_EQ(fell.reward, -100.0);
  EXPECT_FALSE(fell.done());
}
