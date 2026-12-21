// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 V SS Karthik

#include "phala/replay/prioritized.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <stdexcept>

namespace phala::replay {

SumTree::SumTree(std::size_t capacity) : capacity_(capacity) {
  if (capacity_ == 0) {
    throw std::invalid_argument("SumTree: capacity must be > 0.");
  }
  tree_capacity_ = 1;
  while (tree_capacity_ < capacity_) {
    tree_capacity_ *= 2;
  }
  tree_.assign(2 * tree_capacity_, 0.0);
}

void SumTree::update(std::size_t data_idx, Scalar priority) {
  if (data_idx >= capacity_) {
    throw std::out_of_range("SumTree::update: index out of bounds.");
  }
  if (priority < 0.0 || !std::isfinite(priority)) {
    throw std::invalid_argument(
        "SumTree::update: priority must be finite and >= 0.");
  }

  std::size_t tree_idx = tree_capacity_ + data_idx;
  const Scalar delta = priority - tree_[tree_idx];
  tree_[tree_idx] = priority;

  while (tree_idx > 1) {
    tree_idx /= 2;
    tree_[tree_idx] += delta;
  }
}

void SumTree::clear() { std::fill(tree_.begin(), tree_.end(), 0.0); }

Scalar SumTree::get(std::size_t data_idx) const {
  if (data_idx >= capacity_) {
    throw std::out_of_range("SumTree::get: index out of bounds.");
  }
  return tree_[tree_capacity_ + data_idx];
}

std::size_t SumTree::find_prefix(Scalar mass,
                                 std::size_t max_valid_size) const {
  if (max_valid_size == 0) {
    throw std::logic_error("SumTree::find_prefix: tree is empty.");
  }

  std::size_t node = 1;
  while (node < tree_capacity_) {
    const std::size_t left = node * 2;
    if (mass <= tree_[left]) {
      node = left;
    } else {
      mass -= tree_[left];
      node = left + 1;
    }
  }

  const std::size_t data_idx = node - tree_capacity_;
  return std::min(data_idx, max_valid_size - 1);
}

PrioritizedReplayBuffer::PrioritizedReplayBuffer(std::size_t capacity,
                                                 std::size_t state_dim,
                                                 Scalar alpha, Scalar beta,
                                                 Scalar eps, Seed seed)
    : capacity_(capacity), state_dim_(state_dim), alpha_(alpha), beta_(beta),
      eps_(eps), rng_(seed), tree_(capacity) {
  if (capacity_ == 0) {
    throw std::invalid_argument(
        "PrioritizedReplayBuffer: capacity must be > 0.");
  }
  if (state_dim_ == 0) {
    throw std::invalid_argument(
        "PrioritizedReplayBuffer: state_dim must be > 0.");
  }
  if (alpha_ < 0.0 || alpha_ > 1.0) {
    throw std::invalid_argument(
        "PrioritizedReplayBuffer: alpha must be in [0, 1].");
  }
  if (beta_ < 0.0 || beta_ > 1.0) {
    throw std::invalid_argument(
        "PrioritizedReplayBuffer: beta must be in [0, 1].");
  }
  if (eps_ <= 0.0) {
    throw std::invalid_argument("PrioritizedReplayBuffer: eps must be > 0.");
  }

  states_.assign(capacity_ * state_dim_, 0.0);
  next_states_.assign(capacity_ * state_dim_, 0.0);
  actions_.assign(capacity_, 0);
  rewards_.assign(capacity_, 0.0);
  terminated_.assign(capacity_, 0);
  truncated_.assign(capacity_, 0);
}

void PrioritizedReplayBuffer::push(const std::vector<Scalar> &state, i64 action,
                                   Scalar reward,
                                   const std::vector<Scalar> &next_state,
                                   bool terminated, bool truncated) {
  if (state.size() != state_dim_ || next_state.size() != state_dim_) {
    throw std::invalid_argument(
        "PrioritizedReplayBuffer::push: state dimension mismatch.");
  }

  const std::size_t off = cursor_ * state_dim_;
  std::memcpy(states_.data() + off, state.data(), state_dim_ * sizeof(Scalar));
  std::memcpy(next_states_.data() + off, next_state.data(),
              state_dim_ * sizeof(Scalar));
  actions_[cursor_] = action;
  rewards_[cursor_] = reward;
  terminated_[cursor_] = terminated ? 1 : 0;
  truncated_[cursor_] = truncated ? 1 : 0;

  // Assign max_priority_ so newly added transitions are guaranteed to be
  // sampled
  tree_.update(cursor_, std::pow(max_priority_, alpha_));

  cursor_ = (cursor_ + 1) % capacity_;
  size_ = std::min(size_ + 1, capacity_);
}

void PrioritizedReplayBuffer::push(const std::vector<Scalar> &state, i64 action,
                                   Scalar reward,
                                   const std::vector<Scalar> &next_state,
                                   StepFlags flags) {
  push(state, action, reward, next_state, flags.terminated, flags.truncated);
}

PrioritizedBatch PrioritizedReplayBuffer::sample(std::size_t batch_size) {
  if (batch_size == 0) {
    throw std::invalid_argument(
        "PrioritizedReplayBuffer::sample: batch_size must be > 0.");
  }
  if (batch_size > size_) {
    throw std::invalid_argument("PrioritizedReplayBuffer::sample: batch_size "
                                "exceeds current buffer size.");
  }

  const Scalar total_p = tree_.total();
  if (total_p <= 0.0) {
    throw std::logic_error(
        "PrioritizedReplayBuffer::sample: total priority is non-positive.");
  }

  PrioritizedBatch out;
  out.transitions.batch_size = batch_size;
  out.transitions.state_dim = state_dim_;
  out.transitions.states.resize(batch_size * state_dim_);
  out.transitions.next_states.resize(batch_size * state_dim_);
  out.transitions.actions.resize(batch_size);
  out.transitions.rewards.resize(batch_size);
  out.transitions.terminated.resize(batch_size);
  out.transitions.truncated.resize(batch_size);
  out.indices.resize(batch_size);
  out.weights.resize(batch_size);

  const Scalar segment = total_p / static_cast<Scalar>(batch_size);
  const Scalar inv_n = 1.0 / static_cast<Scalar>(size_);
  Scalar max_weight = 0.0;

  for (std::size_t i = 0; i < batch_size; ++i) {
    const Scalar lo = segment * static_cast<Scalar>(i);
    const Scalar hi = segment * static_cast<Scalar>(i + 1);
    const Scalar mass = rng_.uniform_real(lo, hi);
    const std::size_t idx = tree_.find_prefix(mass, size_);

    const std::size_t src_off = idx * state_dim_;
    const std::size_t dst_off = i * state_dim_;
    std::memcpy(out.transitions.states.data() + dst_off,
                states_.data() + src_off, state_dim_ * sizeof(Scalar));
    std::memcpy(out.transitions.next_states.data() + dst_off,
                next_states_.data() + src_off, state_dim_ * sizeof(Scalar));
    out.transitions.actions[i] = actions_[idx];
    out.transitions.rewards[i] = rewards_[idx];
    out.transitions.terminated[i] = terminated_[idx];
    out.transitions.truncated[i] = truncated_[idx];
    out.indices[i] = idx;

    const Scalar p = std::max(tree_.get(idx), eps_);
    const Scalar prob = p / total_p;
    const Scalar w = std::pow(static_cast<Scalar>(size_) * prob, -beta_);
    out.weights[i] = w;
    if (w > max_weight) {
      max_weight = w;
    }
    (void)inv_n;
  }

  if (max_weight > 0.0) {
    const Scalar inv_max = 1.0 / max_weight;
    for (Scalar &w : out.weights) {
      w *= inv_max;
    }
  }

  return out;
}

void PrioritizedReplayBuffer::update_priorities(
    const std::vector<std::size_t> &indices,
    const std::vector<Scalar> &td_errors) {
  if (indices.size() != td_errors.size()) {
    throw std::invalid_argument("PrioritizedReplayBuffer::update_priorities: "
                                "indices and td_errors size mismatch.");
  }

  for (std::size_t i = 0; i < indices.size(); ++i) {
    if (indices[i] >= size_) {
      throw std::out_of_range(
          "PrioritizedReplayBuffer::update_priorities: index out of bounds.");
    }
    const Scalar raw_p = std::abs(td_errors[i]) + eps_;
    if (raw_p > max_priority_) {
      max_priority_ = raw_p;
    }
    tree_.update(indices[i], std::pow(raw_p, alpha_));
  }
}

void PrioritizedReplayBuffer::set_beta(Scalar beta) {
  if (beta < 0.0 || beta > 1.0) {
    throw std::invalid_argument(
        "PrioritizedReplayBuffer::set_beta: beta must be in [0, 1].");
  }
  beta_ = beta;
}

void PrioritizedReplayBuffer::clear() {
  size_ = 0;
  cursor_ = 0;
  max_priority_ = 1.0;
  tree_.clear();
}

void PrioritizedReplayBuffer::seed(Seed new_seed) { rng_.seed(new_seed); }

} // namespace phala::replay
