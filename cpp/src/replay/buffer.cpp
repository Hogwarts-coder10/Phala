// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 V SS Karthik

#include "phala/replay/buffer.hpp"

#include <algorithm>
#include <cstring>
#include <stdexcept>

namespace phala::replay {

ReplayBuffer::ReplayBuffer(std::size_t capacity, std::size_t state_dim,
                           Seed seed)
    : capacity_(capacity), state_dim_(state_dim), rng_(seed) {
  if (capacity_ == 0) {
    throw std::invalid_argument("ReplayBuffer: capacity must be > 0.");
  }
  if (state_dim_ == 0) {
    throw std::invalid_argument("ReplayBuffer: state_dim must be > 0.");
  }

  states_.assign(capacity_ * state_dim_, 0.0);
  next_states_.assign(capacity_ * state_dim_, 0.0);
  actions_.assign(capacity_, 0);
  rewards_.assign(capacity_, 0.0);
  terminated_.assign(capacity_, 0);
  truncated_.assign(capacity_, 0);
}

void ReplayBuffer::push(const std::vector<Scalar> &state, i64 action,
                        Scalar reward, const std::vector<Scalar> &next_state,
                        bool terminated, bool truncated) {
  if (state.size() != state_dim_ || next_state.size() != state_dim_) {
    throw std::invalid_argument(
        "ReplayBuffer::push: state dimension mismatch.");
  }

  const std::size_t off = cursor_ * state_dim_;
  std::memcpy(states_.data() + off, state.data(), state_dim_ * sizeof(Scalar));
  std::memcpy(next_states_.data() + off, next_state.data(),
              state_dim_ * sizeof(Scalar));
  actions_[cursor_] = action;
  rewards_[cursor_] = reward;
  terminated_[cursor_] = terminated ? 1 : 0;
  truncated_[cursor_] = truncated ? 1 : 0;

  cursor_ = (cursor_ + 1) % capacity_;
  size_ = std::min(size_ + 1, capacity_);
}

void ReplayBuffer::push(const std::vector<Scalar> &state, i64 action,
                        Scalar reward, const std::vector<Scalar> &next_state,
                        StepFlags flags) {
  push(state, action, reward, next_state, flags.terminated, flags.truncated);
}

TransitionBatch ReplayBuffer::sample(std::size_t batch_size) {
  if (batch_size == 0) {
    throw std::invalid_argument(
        "ReplayBuffer::sample: batch_size must be > 0.");
  }
  if (batch_size > size_) {
    throw std::invalid_argument(
        "ReplayBuffer::sample: batch_size exceeds current buffer size.");
  }

  TransitionBatch batch;
  batch.batch_size = batch_size;
  batch.state_dim = state_dim_;
  batch.states.resize(batch_size * state_dim_);
  batch.next_states.resize(batch_size * state_dim_);
  batch.actions.resize(batch_size);
  batch.rewards.resize(batch_size);
  batch.terminated.resize(batch_size);
  batch.truncated.resize(batch_size);

  for (std::size_t i = 0; i < batch_size; ++i) {
    const std::size_t idx = static_cast<std::size_t>(
        rng_.uniform_int(0, static_cast<i64>(size_) - 1));
    const std::size_t src_off = idx * state_dim_;
    const std::size_t dst_off = i * state_dim_;

    std::memcpy(batch.states.data() + dst_off, states_.data() + src_off,
                state_dim_ * sizeof(Scalar));
    std::memcpy(batch.next_states.data() + dst_off,
                next_states_.data() + src_off, state_dim_ * sizeof(Scalar));
    batch.actions[i] = actions_[idx];
    batch.rewards[i] = rewards_[idx];
    batch.terminated[i] = terminated_[idx];
    batch.truncated[i] = truncated_[idx];
  }

  return batch;
}

void ReplayBuffer::clear() {
  size_ = 0;
  cursor_ = 0;
}

void ReplayBuffer::seed(Seed new_seed) { rng_.seed(new_seed); }

} // namespace phala::replay
