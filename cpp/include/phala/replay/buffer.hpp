// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 V SS Karthik

#pragma once

#include <cstddef>
#include <vector>

#include "phala/core/types.hpp"
#include "phala/random/rng.hpp"

namespace phala::replay {

struct TransitionBatch {
  std::size_t batch_size{0};
  std::size_t state_dim{0};
  std::vector<Scalar> states;      // (batch_size, state_dim)
  std::vector<i64> actions;        // (batch_size,)
  std::vector<Scalar> rewards;     // (batch_size,)
  std::vector<Scalar> next_states; // (batch_size, state_dim)
  std::vector<u8> terminated;      // (batch_size,)
  std::vector<u8> truncated;       // (batch_size,)
};

class ReplayBuffer {
public:
  ReplayBuffer(std::size_t capacity, std::size_t state_dim,
               Seed seed = random::Rng::default_seed());

  void push(const std::vector<Scalar> &state, i64 action, Scalar reward,
            const std::vector<Scalar> &next_state, bool terminated,
            bool truncated);

  void push(const std::vector<Scalar> &state, i64 action, Scalar reward,
            const std::vector<Scalar> &next_state, StepFlags flags);

  [[nodiscard]] TransitionBatch sample(std::size_t batch_size);

  void clear();
  void seed(Seed new_seed);

  [[nodiscard]] std::size_t capacity() const noexcept { return capacity_; }
  [[nodiscard]] std::size_t state_dim() const noexcept { return state_dim_; }
  [[nodiscard]] std::size_t size() const noexcept { return size_; }
  [[nodiscard]] std::size_t cursor() const noexcept { return cursor_; }
  [[nodiscard]] bool empty() const noexcept { return size_ == 0; }
  [[nodiscard]] bool full() const noexcept { return size_ == capacity_; }

private:
  std::size_t capacity_{0};
  std::size_t state_dim_{0};
  std::size_t size_{0};
  std::size_t cursor_{0};
  random::Rng rng_;

  std::vector<Scalar> states_;
  std::vector<Scalar> next_states_;
  std::vector<i64> actions_;
  std::vector<Scalar> rewards_;
  std::vector<u8> terminated_;
  std::vector<u8> truncated_;
};

} // namespace phala::replay
