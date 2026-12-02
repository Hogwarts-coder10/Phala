// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 V SS Karthik

#include "phala/random/rng.hpp"

#include <array>
#include <stdexcept>

#include "phala/core/validation.hpp"

namespace phala::random {

Rng::Rng(core::Seed seed)
    : initial_seed_(seed), spawn_counter_(0), engine_(seed) {}

void Rng::seed(core::Seed new_seed) {
  initial_seed_ = new_seed;
  spawn_counter_ = 0;
  engine_.seed(new_seed);
}

Rng Rng::spawn() {
  ++spawn_counter_;
  const core::u64 w0 = engine_();
  const core::u64 w1 = engine_();

  std::array<core::u32, 8> seed_words{
      static_cast<core::u32>(initial_seed_ & 0xFFFFFFFFULL),
      static_cast<core::u32>(initial_seed_ >> 32),
      static_cast<core::u32>(spawn_counter_ & 0xFFFFFFFFULL),
      static_cast<core::u32>(spawn_counter_ >> 32),
      static_cast<core::u32>(w0 & 0xFFFFFFFFULL),
      static_cast<core::u32>(w0 >> 32),
      static_cast<core::u32>(w1 & 0xFFFFFFFFULL),
      static_cast<core::u32>(w1 >> 32),
  };

  std::seed_seq seq(seed_words.begin(), seed_words.end());
  Rng child(0);
  child.engine_.seed(seq);
  child.initial_seed_ = child.engine_();
  child.spawn_counter_ = 0;
  return child;
}

core::u64 Rng::next_u64() { return engine_(); }

core::i64 Rng::uniform_int(core::i64 low, core::i64 high) {
  if (low > high) {
    throw std::invalid_argument("uniform_int requires low <= high");
  }
  std::uniform_int_distribution<core::i64> dist(low, high);
  return dist(engine_);
}

core::Scalar Rng::uniform_real(core::Scalar low, core::Scalar high) {
  core::check_finite(low, "low");
  core::check_finite(high, "high");
  if (low >= high) {
    throw std::invalid_argument("uniform_real requires low < high");
  }
  std::uniform_real_distribution<core::Scalar> dist(low, high);
  return dist(engine_);
}

core::Scalar Rng::normal(core::Scalar mean, core::Scalar stddev) {
  core::check_finite(mean, "mean");
  core::check_non_negative(stddev, "stddev");
  if (stddev == 0.0) {
    return mean;
  }
  std::normal_distribution<core::Scalar> dist(mean, stddev);
  return dist(engine_);
}

bool Rng::bernoulli(core::Scalar p) {
  core::check_probability(p, "p");
  std::bernoulli_distribution dist(p);
  return dist(engine_);
}

core::usize Rng::categorical(std::span<const core::Scalar> weights) {
  if (weights.empty()) {
    throw std::invalid_argument("categorical weights must not be empty");
  }
  core::Scalar total = 0.0;
  for (core::Scalar w : weights) {
    core::check_non_negative(w, "weight");
    total += w;
  }
  if (total <= 0.0) {
    throw std::invalid_argument("categorical weights must have positive sum");
  }
  std::discrete_distribution<core::usize> dist(weights.begin(), weights.end());
  return dist(engine_);
}

} // namespace phala::random
