// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 V SS Karthik

#pragma once

#include <string>
#include <vector>

#include "phala/core/types.hpp"

namespace phala::dp {

struct SolverStatus {
  bool converged{false};
  i64 iterations{0};
  Scalar final_bellman_residual{0.0};
  std::vector<Scalar> residual_history{};
};

struct ActionContribution {
  StateId next_state{core::kInvalidState};
  Scalar probability{0.0};
  Scalar reward{0.0};
  Scalar next_state_value{0.0};
  Scalar discounted_return{
      0.0}; // probability * (reward + gamma * next_state_value)
};

struct ActionBreakdown {
  ActionId action{core::kInvalidAction};
  Scalar q_value{0.0};
  Scalar advantage{0.0}; // q_value - V(s)
  Scalar policy_prob{0.0};
  bool is_optimal{false};
  std::vector<ActionContribution> branches{};
};

struct StateExplanation {
  StateId state{core::kInvalidState};
  Scalar state_value{0.0};
  ActionId optimal_action{core::kInvalidAction};
  ActionId policy_action{core::kInvalidAction};
  Scalar policy_entropy{0.0};
  std::vector<ActionBreakdown> actions{};
  std::string summary{};
};

struct DpSolution {
  i64 num_states{0};
  i64 num_actions{0};
  std::vector<Scalar> values{};   // Shape: (S,)
  std::vector<Scalar> q_values{}; // Shape: (S * A,) row-major [s * A + a]
  std::vector<ActionId> policy{}; // Shape: (S,) greedy / deterministic action
  std::vector<Scalar> policy_probs{}; // Shape: (S * A,) row-major [s * A + a]
  SolverStatus status{};
};

} // namespace phala::dp
