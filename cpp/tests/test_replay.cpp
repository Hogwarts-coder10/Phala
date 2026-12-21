// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 V SS Karthik

#include <gtest/gtest.h>

#include <cmath>
#include <vector>

#include "phala/replay/buffer.hpp"
#include "phala/replay/prioritized.hpp"

using phala::replay::PrioritizedReplayBuffer;
using phala::replay::ReplayBuffer;
using phala::replay::SumTree;

TEST(ReplayBufferTest, WrapAroundAndFlagSeparation) {
  ReplayBuffer buf(/*capacity=*/3, /*state_dim=*/2, /*seed=*/42);

  buf.push({0.0, 0.0}, 0, 1.0, {1.0, 0.0}, false, false);
  buf.push({1.0, 0.0}, 1, 2.0, {2.0, 0.0}, false, true);  // truncated only
  buf.push({2.0, 0.0}, 2, 3.0, {3.0, 0.0}, true, false);  // terminated only
  buf.push({3.0, 0.0}, 3, 4.0, {4.0, 0.0}, false, false); // overwrites index 0

  EXPECT_EQ(buf.size(), 3u);
  EXPECT_TRUE(buf.full());

  auto batch = buf.sample(3);
  for (std::size_t i = 0; i < batch.batch_size; ++i) {
    EXPECT_NE(batch.actions[i], 0); // oldest transition was overwritten
    if (batch.actions[i] == 1) {
      EXPECT_EQ(batch.terminated[i], 0);
      EXPECT_EQ(batch.truncated[i], 1);
    } else if (batch.actions[i] == 2) {
      EXPECT_EQ(batch.terminated[i], 1);
      EXPECT_EQ(batch.truncated[i], 0);
    }
  }
}

TEST(ReplayBufferTest, DeterministicSamplingAcrossSeeds) {
  ReplayBuffer a(10, 2, 123);
  ReplayBuffer b(10, 2, 123);

  for (int i = 0; i < 8; ++i) {
    a.push({static_cast<double>(i), 0.0}, i, static_cast<double>(i), {0.0, 1.0},
           false, false);
    b.push({static_cast<double>(i), 0.0}, i, static_cast<double>(i), {0.0, 1.0},
           false, false);
  }

  auto ba = a.sample(5);
  auto bb = b.sample(5);
  EXPECT_EQ(ba.actions, bb.actions);
  EXPECT_EQ(ba.rewards, bb.rewards);
}

TEST(PrioritizedReplayTest, SumTreeTotalAndPrefixLookup) {
  SumTree tree(5);
  tree.update(0, 1.0);
  tree.update(1, 3.0);
  tree.update(2, 6.0);
  EXPECT_NEAR(tree.total(), 10.0, 1e-12);

  EXPECT_EQ(tree.find_prefix(0.5, 3), 0u);
  EXPECT_EQ(tree.find_prefix(2.5, 3), 1u);
  EXPECT_EQ(tree.find_prefix(7.0, 3), 2u);
}

TEST(PrioritizedReplayTest, PriorityBiasAndNormalizedISWeights) {
  PrioritizedReplayBuffer buf(10, 2, /*alpha=*/1.0, /*beta=*/0.5, /*eps=*/1e-6,
                              /*seed=*/42);
  for (int i = 0; i < 4; ++i) {
    buf.push({static_cast<double>(i), 0.0}, i, 0.0, {0.0, 0.0}, false, false);
  }

  // Strongly favor index 3
  buf.update_priorities({0, 1, 2, 3}, {0.01, 0.01, 0.01, 100.0});
  EXPECT_GT(buf.max_priority(), 99.0);

  auto batch = buf.sample(4);
  double max_w = 0.0;
  for (double w : batch.weights) {
    EXPECT_GT(w, 0.0);
    EXPECT_LE(w, 1.0 + 1e-12);
    max_w = std::max(max_w, w);
  }
  EXPECT_NEAR(max_w, 1.0, 1e-12);

  // Explicit beta mutation only
  EXPECT_NEAR(buf.beta(), 0.5, 1e-12);
  buf.set_beta(0.8);
  EXPECT_NEAR(buf.beta(), 0.8, 1e-12);
}
