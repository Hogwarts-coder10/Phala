// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 V SS Karthik

#include "phala/policies/policy.hpp"

#include <algorithm>
#include <cmath>
#include <limits>
#include <stdexcept>
#include <vector>

namespace phala::policies {

namespace {
constexpr Scalar kTieTol = 1e-12;
} // namespace

// --- RandomPolicy ---

ActionId RandomPolicy::select_action(std::span<const Scalar> q_values) {
  validate_q_values(q_values);
  return rng_.uniform_int(0, num_actions_ - 1);
}

void RandomPolicy::action_probs(std::span<const Scalar> q_values,
                                std::span<Scalar> out_probs) const {
  validate_buffers(q_values, out_probs);
  const Scalar uniform_p = 1.0 / static_cast<Scalar>(num_actions_);
  std::fill(out_probs.begin(), out_probs.end(), uniform_p);
}

// --- GreedyPolicy ---

ActionId GreedyPolicy::select_action(std::span<const Scalar> q_values) {
  validate_q_values(q_values);
  return argmax_random_tie(q_values);
}

void GreedyPolicy::action_probs(std::span<const Scalar> q_values,
                                std::span<Scalar> out_probs) const {
  validate_buffers(q_values, out_probs);

  Scalar best_val = -std::numeric_limits<Scalar>::infinity();
  for (Scalar q : q_values) {
    if (q > best_val) {
      best_val = q;
    }
  }

  i64 tie_count = 0;
  for (Scalar q : q_values) {
    if (std::abs(q - best_val) <= kTieTol) {
      ++tie_count;
    }
  }

  const Scalar tie_prob = 1.0 / static_cast<Scalar>(tie_count);
  for (i64 a = 0; a < num_actions_; ++a) {
    const usize idx = static_cast<usize>(a);
    out_probs[idx] =
        (std::abs(q_values[idx] - best_val) <= kTieTol) ? tie_prob : 0.0;
  }
}

// --- EpsilonGreedyPolicy ---

EpsilonGreedyPolicy::EpsilonGreedyPolicy(i64 num_actions,
                                         ParameterSchedule schedule, Seed seed)
    : Policy(num_actions, seed), schedule_(schedule) {
  schedule_.validate(/*lower_bound=*/0.0, /*upper_bound=*/1.0,
                     /*strict_positive=*/false);
}

ActionId EpsilonGreedyPolicy::select_action(std::span<const Scalar> q_values) {
  validate_q_values(q_values);
  const Scalar eps = epsilon();
  if (eps > 0.0 && rng_.uniform_real(0.0, 1.0) < eps) {
    return rng_.uniform_int(0, num_actions_ - 1);
  }
  return argmax_random_tie(q_values);
}

void EpsilonGreedyPolicy::action_probs(std::span<const Scalar> q_values,
                                       std::span<Scalar> out_probs) const {
  validate_buffers(q_values, out_probs);

  const Scalar eps = epsilon();
  const Scalar base_prob = eps / static_cast<Scalar>(num_actions_);

  Scalar best_val = -std::numeric_limits<Scalar>::infinity();
  for (Scalar q : q_values) {
    if (q > best_val) {
      best_val = q;
    }
  }

  i64 tie_count = 0;
  for (Scalar q : q_values) {
    if (std::abs(q - best_val) <= kTieTol) {
      ++tie_count;
    }
  }

  const Scalar greedy_bonus = (1.0 - eps) / static_cast<Scalar>(tie_count);
  for (i64 a = 0; a < num_actions_; ++a) {
    const usize idx = static_cast<usize>(a);
    out_probs[idx] =
        base_prob +
        ((std::abs(q_values[idx] - best_val) <= kTieTol) ? greedy_bonus : 0.0);
  }
}

// --- SoftmaxPolicy ---

SoftmaxPolicy::SoftmaxPolicy(i64 num_actions, ParameterSchedule schedule,
                             Seed seed)
    : Policy(num_actions, seed), schedule_(schedule) {
  schedule_.validate(/*lower_bound=*/0.0,
                     /*upper_bound=*/std::numeric_limits<Scalar>::infinity(),
                     /*strict_positive=*/true);
}

void SoftmaxPolicy::action_probs(std::span<const Scalar> q_values,
                                 std::span<Scalar> out_probs) const {
  validate_buffers(q_values, out_probs);

  const Scalar tau = temperature();
  Scalar max_scaled = -std::numeric_limits<Scalar>::infinity();
  for (Scalar q : q_values) {
    const Scalar scaled = q / tau;
    if (scaled > max_scaled) {
      max_scaled = scaled;
    }
  }

  // Log-sum-exp subtraction avoids overflow for large Q or small temperature.
  Scalar sum_exp = 0.0;
  for (i64 a = 0; a < num_actions_; ++a) {
    const usize idx = static_cast<usize>(a);
    const Scalar e = std::exp((q_values[idx] / tau) - max_scaled);
    out_probs[idx] = e;
    sum_exp += e;
  }

  for (i64 a = 0; a < num_actions_; ++a) {
    out_probs[static_cast<usize>(a)] /= sum_exp;
  }
}

ActionId SoftmaxPolicy::select_action(std::span<const Scalar> q_values) {
  validate_q_values(q_values);
  std::vector<Scalar> probs(static_cast<usize>(num_actions_), 0.0);
  action_probs(q_values, probs);
  return static_cast<ActionId>(rng_.categorical(probs));
}

} // namespace phala::policies
