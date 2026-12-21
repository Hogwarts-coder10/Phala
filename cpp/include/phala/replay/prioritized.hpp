// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 V SS Karthik

#pragma once

#include <cstddef>
#include <vector>

#include "phala/core/types.hpp"
#include "phala/random/rng.hpp"
#include "phala/replay/buffer.hpp"

namespace phala::replay {

struct PrioritizedBatch {
  TransitionBatch transitions;
  std::vector<std::size_t> indices; // (batch_size,) leaf indices in [0, size)
  std::vector<Scalar> weights; // (batch_size,) normalized IS weights in (0, 1]
};

class SumTree {
public:
  explicit SumTree(std::size_t capacity);

  void update(std::size_t data_idx, Scalar priority);
  void clear();

  [[nodiscard]] std::size_t find_prefix(Scalar mass,
                                        std::size_t max_valid_size) const;
  [[nodiscard]] Scalar get(std::size_t data_idx) const;
  [[nodiscard]] Scalar total() const noexcept { return tree_[1]; }
  [[nodiscard]] std::size_t capacity() const noexcept { return capacity_; }

private:
  std::size_t capacity_{0};
  std::size_t tree_capacity_{1};
  std::vector<Scalar> tree_; // 1-indexed binary tree of size 2 * tree_capacity_
};

class PrioritizedReplayBuffer {
public:
  PrioritizedReplayBuffer(std::size_t capacity, std::size_t state_dim,
                          Scalar alpha = 0.6, Scalar beta = 0.4,
                          Scalar eps = 1e-6,
                          Seed seed = random::Rng::default_seed());

  void push(const std::vector<Scalar> &state, i64 action, Scalar reward,
            const std::vector<Scalar> &next_state, bool terminated,
            bool truncated);

  void push(const std::vector<Scalar> &state, i64 action, Scalar reward,
            const std::vector<Scalar> &next_state, StepFlags flags);

  [[nodiscard]] PrioritizedBatch sample(std::size_t batch_size);

  void update_priorities(const std::vector<std::size_t> &indices,
                         const std::vector<Scalar> &td_errors);

  void set_beta(Scalar beta);
  void clear();
  void seed(Seed new_seed);

  [[nodiscard]] std::size_t capacity() const noexcept { return capacity_; }
  [[nodiscard]] std::size_t state_dim() const noexcept { return state_dim_; }
  [[nodiscard]] std::size_t size() const noexcept { return size_; }
  [[nodiscard]] bool empty() const noexcept { return size_ == 0; }
  [[nodiscard]] bool full() const noexcept { return size_ == capacity_; }
  [[nodiscard]] Scalar alpha() const noexcept { return alpha_; }
  [[nodiscard]] Scalar beta() const noexcept { return beta_; }
  [[nodiscard]] Scalar eps() const noexcept { return eps_; }
  [[nodiscard]] Scalar max_priority() const noexcept { return max_priority_; }
  [[nodiscard]] Scalar total_priority() const noexcept { return tree_.total(); }

private:
  std::size_t capacity_{0};
  std::size_t state_dim_{0};
  std::size_t size_{0};
  std::size_t cursor_{0};
  Scalar alpha_{0.6};
  Scalar beta_{0.4};
  Scalar eps_{1e-6};
  Scalar max_priority_{1.0};
  random::Rng rng_;

  SumTree tree_;
  std::vector<Scalar> states_;
  std::vector<Scalar> next_states_;
  std::vector<i64> actions_;
  std::vector<Scalar> rewards_;
  std::vector<u8> terminated_;
  std::vector<u8> truncated_;
};

} // namespace phala::replay
