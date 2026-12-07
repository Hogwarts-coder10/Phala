// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 V SS Karthik

#pragma once

#include <algorithm>
#include <cmath>
#include <stdexcept>
#include <string>
#include <vector>

#include "phala/core/types.hpp"
#include "phala/core/validation.hpp"

namespace phala::agents {

enum class DecayMode {
  Exponential = 0,
  Linear = 1,
};

struct EpsilonSchedule {
  Scalar initial_epsilon{1.0};
  Scalar min_epsilon{0.05};
  Scalar decay_rate{0.995};
  DecayMode mode{DecayMode::Exponential};
  i64 decay_steps{1000};

  void validate() const {
    core::check_probability(initial_epsilon, "initial_epsilon");
    core::check_probability(min_epsilon, "min_epsilon");
    if (min_epsilon > initial_epsilon) {
      throw std::invalid_argument("min_epsilon cannot exceed initial_epsilon");
    }
    core::check_finite(decay_rate, "decay_rate");
    if (decay_rate <= 0.0 || decay_rate > 1.0) {
      throw std::invalid_argument("decay_rate must be in (0, 1]");
    }
    if (decay_steps <= 0) {
      throw std::invalid_argument("decay_steps must be positive");
    }
  }

  [[nodiscard]] Scalar value_at(i64 episode) const {
    if (episode <= 0) {
      return initial_epsilon;
    }
    if (mode == DecayMode::Linear) {
      const Scalar frac = std::min<Scalar>(
          1.0, static_cast<Scalar>(episode) / static_cast<Scalar>(decay_steps));
      return initial_epsilon - frac * (initial_epsilon - min_epsilon);
    }
    const Scalar decayed =
        initial_epsilon * std::pow(decay_rate, static_cast<Scalar>(episode));
    return std::max(min_epsilon, decayed);
  }
};

struct TrainingHistory {
  std::vector<Scalar> episode_returns{};
  std::vector<i64> episode_lengths{};
  std::vector<Scalar> epsilons{};
  std::vector<Scalar> mean_td_errors{};

  void clear() {
    episode_returns.clear();
    episode_lengths.clear();
    epsilons.clear();
    mean_td_errors.clear();
  }

  void reserve(usize n) {
    episode_returns.reserve(n);
    episode_lengths.reserve(n);
    epsilons.reserve(n);
    mean_td_errors.reserve(n);
  }
};

struct TabularActionInfo {
  ActionId action{core::kInvalidAction};
  Scalar q_value{0.0};
  Scalar q_value_b{0.0};
  Scalar advantage{0.0};
  i64 visit_count{0};
  Scalar policy_prob{0.0};
  bool is_greedy{false};
};

struct TabularStateExplanation {
  StateId state{core::kInvalidState};
  Scalar state_value{0.0};
  ActionId greedy_action{core::kInvalidAction};
  Scalar policy_entropy{0.0};
  i64 total_visits{0};
  Scalar uncertainty_score{1.0};
  std::vector<TabularActionInfo> actions{};
  std::string summary{};
};

} // namespace phala::agents
