// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 V SS Karthik

#pragma once

#include <random>
#include <span>

#include "phala/core/types.hpp"

namespace phala::random {

class Rng {
public:
  explicit Rng(core::Seed seed = default_seed());

  void seed(core::Seed new_seed);
  [[nodiscard]] core::Seed initial_seed() const noexcept {
    return initial_seed_;
  }

  // Create a deterministic, statistically independent child RNG stream
  [[nodiscard]] Rng spawn();

  // Raw 64-bit unsigned integer
  [[nodiscard]] core::u64 next_u64();

  // Uniform integer in [low, high] (inclusive)
  [[nodiscard]] core::i64 uniform_int(core::i64 low, core::i64 high);

  // Uniform real in [low, high)
  [[nodiscard]] core::Scalar uniform_real(core::Scalar low = 0.0,
                                          core::Scalar high = 1.0);

  // Normal distribution N(mean, stddev^2)
  [[nodiscard]] core::Scalar normal(core::Scalar mean = 0.0,
                                    core::Scalar stddev = 1.0);

  // Bernoulli trial with success probability p in [0, 1]
  [[nodiscard]] bool bernoulli(core::Scalar p);

  // Sample discrete index according to non-negative weights
  [[nodiscard]] core::usize categorical(std::span<const core::Scalar> weights);

  [[nodiscard]] static constexpr core::Seed default_seed() noexcept {
    return 0x5048414C415F3031ULL; // "PHALA_01"
  }

private:
  core::Seed initial_seed_;
  core::u64 spawn_counter_{0};
  std::mt19937_64 engine_;
};

} // namespace phala::random
