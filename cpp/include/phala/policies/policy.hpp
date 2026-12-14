// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 V SS Karthik

#pragma once

#include <algorithm>
#include <cmath>
#include <limits>
#include <memory>
#include <span>
#include <stdexcept>
#include <string>
#include <vector>

#include "phala/core/types.hpp"
#include "phala/core/validation.hpp"
#include "phala/random/rng.hpp"

namespace phala::policies {

enum class PolicyDecayMode {
  Exponential = 0,
  Linear = 1,
};

struct ParameterSchedule {
  Scalar initial{1.0};
  Scalar minimum{0.05};
  Scalar decay_rate{0.995};
  PolicyDecayMode mode{PolicyDecayMode::Exponential};
  i64 decay_steps{1000};

  void validate(Scalar lower_bound, Scalar upper_bound,
                bool strict_positive = false) const {
    core::check_finite(initial, "initial");
    core::check_finite(minimum, "minimum");
    if (strict_positive) {
      if (initial <= lower_bound || minimum <= lower_bound) {
        throw std::invalid_argument(
            "Schedule initial and minimum must be strictly positive");
      }
    } else {
      if (initial < lower_bound || initial > upper_bound ||
          minimum < lower_bound || minimum > upper_bound) {
        throw std::invalid_argument(
            "Schedule initial and minimum out of valid bounds");
      }
    }
    if (minimum > initial) {
      throw std::invalid_argument("minimum cannot exceed initial");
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
      return initial;
    }
    if (mode == PolicyDecayMode::Linear) {
      const Scalar frac = std::min<Scalar>(
          1.0, static_cast<Scalar>(episode) / static_cast<Scalar>(decay_steps));
      return initial - frac * (initial - minimum);
    }
    const Scalar decayed =
        initial * std::pow(decay_rate, static_cast<Scalar>(episode));
    return std::max(minimum, decayed);
  }
};

/// Abstract C++20 Policy interface for discrete action spaces.
class Policy {
public:
  explicit Policy(i64 num_actions, Seed seed = random::Rng::default_seed())
      : num_actions_(num_actions), rng_(seed) {
    if (num_actions_ <= 0) {
      throw std::invalid_argument("Policy requires num_actions > 0");
    }
  }

  virtual ~Policy() = default;

  Policy(const Policy &) = delete;
  Policy &operator=(const Policy &) = delete;
  Policy(Policy &&) noexcept = default;
  Policy &operator=(Policy &&) noexcept = default;

  [[nodiscard]] i64 num_actions() const noexcept { return num_actions_; }
  [[nodiscard]] Seed initial_seed() const noexcept {
    return rng_.initial_seed();
  }
  [[nodiscard]] i64 episode_count() const noexcept { return episode_count_; }

  /// Select an action given Q(s, .) values for the current state.
  [[nodiscard]] virtual ActionId
  select_action(std::span<const Scalar> q_values) = 0;

  /// Populate out_probs[0..num_actions-1] with pi(a | s).
  virtual void action_probs(std::span<const Scalar> q_values,
                            std::span<Scalar> out_probs) const = 0;

  /// Convenience allocating overload returning pi(. | s).
  [[nodiscard]] std::vector<Scalar>
  action_probs(std::span<const Scalar> q_values) const {
    std::vector<Scalar> probs(static_cast<usize>(num_actions_), 0.0);
    action_probs(q_values, probs);
    return probs;
  }

  /// Advance per-episode exploration schedules (epsilon / temperature).
  virtual void on_episode_end() noexcept { ++episode_count_; }

  /// Reset episode counter and re-seed RNG stream.
  virtual void seed(Seed new_seed) {
    rng_.seed(new_seed);
    episode_count_ = 0;
  }

  virtual void reset() { seed(rng_.initial_seed()); }

  [[nodiscard]] virtual std::string name() const = 0;

protected:
  void validate_q_values(std::span<const Scalar> q_values) const {
    if (static_cast<i64>(q_values.size()) != num_actions_) {
      throw std::invalid_argument(
          "q_values length does not match policy num_actions");
    }
    for (Scalar q : q_values) {
      core::check_finite(q, "q_value");
    }
  }

  void validate_buffers(std::span<const Scalar> q_values,
                        std::span<Scalar> out_probs) const {
    validate_q_values(q_values);
    if (static_cast<i64>(out_probs.size()) != num_actions_) {
      throw std::invalid_argument(
          "out_probs length does not match policy num_actions");
    }
  }

  /// Single-pass reservoir tie-breaking over optimal actions (zero heap alloc).
  [[nodiscard]] ActionId argmax_random_tie(std::span<const Scalar> q_values) {
    Scalar best_val = -std::numeric_limits<Scalar>::infinity();
    for (Scalar q : q_values) {
      if (q > best_val) {
        best_val = q;
      }
    }
    constexpr Scalar kTieTol = 1e-12;
    ActionId chosen = 0;
    i64 tie_count = 0;
    for (i64 a = 0; a < num_actions_; ++a) {
      if (std::abs(q_values[static_cast<usize>(a)] - best_val) <= kTieTol) {
        ++tie_count;
        if (tie_count == 1 || rng_.uniform_int(0, tie_count - 1) == 0) {
          chosen = a;
        }
      }
    }
    return chosen;
  }

  i64 num_actions_;
  random::Rng rng_;
  i64 episode_count_{0};
};

/// Uniform random action selection: pi(a | s) = 1 / |A|.
class RandomPolicy final : public Policy {
public:
  using Policy::action_probs;
  explicit RandomPolicy(i64 num_actions,
                        Seed seed = random::Rng::default_seed())
      : Policy(num_actions, seed) {}

  [[nodiscard]] ActionId
  select_action(std::span<const Scalar> q_values) override;

  void action_probs(std::span<const Scalar> q_values,
                    std::span<Scalar> out_probs) const override;

  [[nodiscard]] std::string name() const override { return "RandomPolicy"; }
};

/// Pure greedy action selection with uniform tie-breaking among optimal
/// actions.
class GreedyPolicy final : public Policy {
public:
  using Policy::action_probs;
  explicit GreedyPolicy(i64 num_actions,
                        Seed seed = random::Rng::default_seed())
      : Policy(num_actions, seed) {}

  [[nodiscard]] ActionId
  select_action(std::span<const Scalar> q_values) override;

  void action_probs(std::span<const Scalar> q_values,
                    std::span<Scalar> out_probs) const override;

  [[nodiscard]] std::string name() const override { return "GreedyPolicy"; }
};

/// Epsilon-greedy policy with optional per-episode decay schedule.
class EpsilonGreedyPolicy final : public Policy {
public:
  using Policy::action_probs;
  EpsilonGreedyPolicy(i64 num_actions, Scalar epsilon = 0.1,
                      Seed seed = random::Rng::default_seed())
      : EpsilonGreedyPolicy(num_actions,
                            ParameterSchedule{epsilon, epsilon, 1.0,
                                              PolicyDecayMode::Exponential, 1},
                            seed) {}

  EpsilonGreedyPolicy(i64 num_actions, ParameterSchedule schedule,
                      Seed seed = random::Rng::default_seed());

  [[nodiscard]] Scalar epsilon() const {
    return schedule_.value_at(episode_count_);
  }

  [[nodiscard]] const ParameterSchedule &schedule() const noexcept {
    return schedule_;
  }

  [[nodiscard]] ActionId
  select_action(std::span<const Scalar> q_values) override;

  void action_probs(std::span<const Scalar> q_values,
                    std::span<Scalar> out_probs) const override;

  [[nodiscard]] std::string name() const override {
    return "EpsilonGreedyPolicy";
  }

private:
  ParameterSchedule schedule_;
};

/// Boltzmann (Softmax) policy: pi(a | s) = exp(Q(s,a)/tau) / sum_b
/// exp(Q(s,b)/tau).
class SoftmaxPolicy final : public Policy {
public:
  using Policy::action_probs;
  SoftmaxPolicy(i64 num_actions, Scalar temperature = 1.0,
                Seed seed = random::Rng::default_seed())
      : SoftmaxPolicy(num_actions,
                      ParameterSchedule{temperature, temperature, 1.0,
                                        PolicyDecayMode::Exponential, 1},
                      seed) {}

  SoftmaxPolicy(i64 num_actions, ParameterSchedule schedule,
                Seed seed = random::Rng::default_seed());

  [[nodiscard]] Scalar temperature() const {
    return schedule_.value_at(episode_count_);
  }

  [[nodiscard]] const ParameterSchedule &schedule() const noexcept {
    return schedule_;
  }

  [[nodiscard]] ActionId
  select_action(std::span<const Scalar> q_values) override;

  void action_probs(std::span<const Scalar> q_values,
                    std::span<Scalar> out_probs) const override;

  [[nodiscard]] std::string name() const override { return "SoftmaxPolicy"; }

private:
  ParameterSchedule schedule_;
};

} // namespace phala::policies
