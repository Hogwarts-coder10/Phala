// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 V SS Karthik

#include "phala/dp/solvers.hpp"

#include <algorithm>
#include <cmath>
#include <limits>
#include <sstream>
#include <stdexcept>

#include "phala/core/validation.hpp"

namespace phala::dp {

namespace {

// Cached sparse transition adjacency extracted once per solver call for O(K *
// S* A) sweeps
struct SparseAdjacency {
  i64 num_states{0};
  i64 num_actions{0};
  Scalar gamma{0.99};
  std::vector<u8> is_terminal{};
  std::vector<std::vector<env::TransitionBranch>>
      table{}; // Indexed by [s * A + a]

  static SparseAdjacency build(const env::TabularMDP &mdp) {
    SparseAdjacency adj;
    adj.num_states = mdp.num_states();
    adj.num_actions = mdp.num_actions();
    adj.gamma = mdp.discount_factor();
    adj.is_terminal = mdp.terminal_mask();
    adj.table.resize(static_cast<usize>(adj.num_states * adj.num_actions));

    for (StateId s = 0; s < adj.num_states; ++s) {
      for (ActionId a = 0; a < adj.num_actions; ++a) {
        const usize idx = static_cast<usize>(s * adj.num_actions + a);
        adj.table[idx] = mdp.branches(s, a, 1e-15);
      }
    }
    return adj;
  }

  [[nodiscard]] Scalar compute_q(StateId s, ActionId a,
                                 const std::vector<Scalar> &values) const {
    if (is_terminal[static_cast<usize>(s)] != 0) {
      return 0.0;
    }
    const usize idx = static_cast<usize>(s * num_actions + a);
    Scalar q = 0.0;
    for (const auto &b : table[idx]) {
      q += b.probability *
           (b.reward + gamma * values[static_cast<usize>(b.next_state)]);
    }
    return q;
  }
};

void validate_solver_params(Scalar theta, i64 max_iterations) {
  core::check_finite(theta, "theta");
  if (theta <= 0.0) {
    throw std::invalid_argument("theta must be strictly positive");
  }
  if (max_iterations <= 0) {
    throw std::invalid_argument("max_iterations must be positive");
  }
}

void populate_q_and_greedy_policy(const SparseAdjacency &adj, DpSolution &sol,
                                  Scalar tie_tol = 1e-12) {
  const usize S = static_cast<usize>(adj.num_states);
  const usize A = static_cast<usize>(adj.num_actions);
  sol.q_values.assign(S * A, 0.0);
  sol.policy.assign(S, 0);

  for (StateId s = 0; s < adj.num_states; ++s) {
    if (adj.is_terminal[static_cast<usize>(s)] != 0) {
      sol.values[static_cast<usize>(s)] = 0.0;
      sol.policy[static_cast<usize>(s)] = 0;
      continue;
    }
    Scalar best_q = -std::numeric_limits<Scalar>::infinity();
    ActionId best_a = 0;
    for (ActionId a = 0; a < adj.num_actions; ++a) {
      const Scalar q = adj.compute_q(s, a, sol.values);
      sol.q_values[static_cast<usize>(s) * A + static_cast<usize>(a)] = q;
      if (q > best_q + tie_tol) {
        best_q = q;
        best_a = a;
      }
    }
    sol.policy[static_cast<usize>(s)] = best_a;
  }
}

} // namespace

DpSolution evaluate_policy(const env::TabularMDP &mdp,
                           std::span<const Scalar> policy_probs, Scalar theta,
                           i64 max_iterations) {
  validate_solver_params(theta, max_iterations);

  const i64 S_i = mdp.num_states();
  const i64 A_i = mdp.num_actions();
  const usize S = static_cast<usize>(S_i);
  const usize A = static_cast<usize>(A_i);

  if (policy_probs.size() != S * A) {
    throw std::invalid_argument(
        "policy_probs size must equal num_states * num_actions");
  }
  for (StateId s = 0; s < S_i; ++s) {
    std::span<const Scalar> row(policy_probs.data() + static_cast<usize>(s) * A,
                                A);
    core::check_probability_distribution(row, 1e-8, "policy_probs row");
  }

  const SparseAdjacency adj = SparseAdjacency::build(mdp);

  DpSolution sol;
  sol.num_states = S_i;
  sol.num_actions = A_i;
  sol.values.assign(S, 0.0);
  sol.policy_probs.assign(policy_probs.begin(), policy_probs.end());
  sol.status.residual_history.reserve(
      static_cast<usize>(std::min<i64>(max_iterations, 1024)));

  // Gauss-Seidel in-place policy evaluation sweeps
  for (i64 iter = 1; iter <= max_iterations; ++iter) {
    Scalar delta = 0.0;
    for (StateId s = 0; s < S_i; ++s) {
      if (adj.is_terminal[static_cast<usize>(s)] != 0) {
        continue;
      }
      const Scalar old_v = sol.values[static_cast<usize>(s)];
      Scalar new_v = 0.0;
      for (ActionId a = 0; a < A_i; ++a) {
        const Scalar pi_sa =
            sol.policy_probs[static_cast<usize>(s) * A + static_cast<usize>(a)];
        if (pi_sa > 0.0) {
          new_v += pi_sa * adj.compute_q(s, a, sol.values);
        }
      }
      sol.values[static_cast<usize>(s)] = new_v;
      delta = std::max(delta, std::abs(new_v - old_v));
    }

    sol.status.iterations = iter;
    sol.status.final_bellman_residual = delta;
    sol.status.residual_history.push_back(delta);

    if (delta < theta) {
      sol.status.converged = true;
      break;
    }
  }

  populate_q_and_greedy_policy(adj, sol);
  return sol;
}

DpSolution evaluate_deterministic_policy(const env::TabularMDP &mdp,
                                         std::span<const ActionId> policy,
                                         Scalar theta, i64 max_iterations) {
  const i64 S_i = mdp.num_states();
  const i64 A_i = mdp.num_actions();
  const usize S = static_cast<usize>(S_i);
  const usize A = static_cast<usize>(A_i);

  if (policy.size() != S) {
    throw std::invalid_argument(
        "Deterministic policy size must equal num_states");
  }

  std::vector<Scalar> probs(S * A, 0.0);
  for (StateId s = 0; s < S_i; ++s) {
    const ActionId a = policy[static_cast<usize>(s)];
    core::check_index_bounds(a, A_i, "policy action");
    probs[static_cast<usize>(s) * A + static_cast<usize>(a)] = 1.0;
  }
  return evaluate_policy(mdp, probs, theta, max_iterations);
}

DpSolution policy_iteration(const env::TabularMDP &mdp, Scalar theta,
                            i64 max_policy_iterations,
                            i64 max_eval_iterations) {
  validate_solver_params(theta, max_policy_iterations);
  validate_solver_params(theta, max_eval_iterations);

  const i64 S_i = mdp.num_states();
  const i64 A_i = mdp.num_actions();
  const usize S = static_cast<usize>(S_i);
  const usize A = static_cast<usize>(A_i);
  constexpr Scalar kTieTol = 1e-12;

  const SparseAdjacency adj = SparseAdjacency::build(mdp);

  DpSolution sol;
  sol.num_states = S_i;
  sol.num_actions = A_i;
  sol.values.assign(S, 0.0);
  sol.policy.assign(S, 0);
  sol.policy_probs.assign(S * A, 0.0);

  for (i64 outer = 1; outer <= max_policy_iterations; ++outer) {
    // 1. Policy Evaluation for current deterministic policy (warm-started from
    // sol.values)
    Scalar eval_delta = 0.0;
    for (i64 eval_iter = 0; eval_iter < max_eval_iterations; ++eval_iter) {
      eval_delta = 0.0;
      for (StateId s = 0; s < S_i; ++s) {
        if (adj.is_terminal[static_cast<usize>(s)] != 0) {
          continue;
        }
        const Scalar old_v = sol.values[static_cast<usize>(s)];
        const ActionId a = sol.policy[static_cast<usize>(s)];
        const Scalar new_v = adj.compute_q(s, a, sol.values);
        sol.values[static_cast<usize>(s)] = new_v;
        eval_delta = std::max(eval_delta, std::abs(new_v - old_v));
      }
      if (eval_delta < theta) {
        break;
      }
    }

    // 2. Policy Improvement
    bool policy_stable = true;
    Scalar max_bellman_gap = 0.0;

    for (StateId s = 0; s < S_i; ++s) {
      if (adj.is_terminal[static_cast<usize>(s)] != 0) {
        continue;
      }
      const ActionId old_a = sol.policy[static_cast<usize>(s)];
      const Scalar old_q = adj.compute_q(s, old_a, sol.values);

      Scalar best_q = old_q;
      ActionId best_a = old_a;

      for (ActionId a = 0; a < A_i; ++a) {
        const Scalar q = adj.compute_q(s, a, sol.values);
        if (q > best_q + kTieTol) {
          best_q = q;
          best_a = a;
        }
      }

      max_bellman_gap =
          std::max(max_bellman_gap,
                   std::abs(best_q - sol.values[static_cast<usize>(s)]));
      if (best_a != old_a) {
        sol.policy[static_cast<usize>(s)] = best_a;
        policy_stable = false;
      }
    }

    sol.status.iterations = outer;
    sol.status.final_bellman_residual = std::max(eval_delta, max_bellman_gap);
    sol.status.residual_history.push_back(sol.status.final_bellman_residual);

    if (policy_stable) {
      sol.status.converged = true;
      break;
    }
  }

  // Populate one-hot policy_probs and Q-values
  std::fill(sol.policy_probs.begin(), sol.policy_probs.end(), 0.0);
  for (StateId s = 0; s < S_i; ++s) {
    const ActionId a = sol.policy[static_cast<usize>(s)];
    sol.policy_probs[static_cast<usize>(s) * A + static_cast<usize>(a)] = 1.0;
  }
  populate_q_and_greedy_policy(adj, sol);
  return sol;
}

DpSolution value_iteration(const env::TabularMDP &mdp, Scalar theta,
                           i64 max_iterations) {
  validate_solver_params(theta, max_iterations);

  const i64 S_i = mdp.num_states();
  const i64 A_i = mdp.num_actions();
  const usize S = static_cast<usize>(S_i);
  const usize A = static_cast<usize>(A_i);

  const SparseAdjacency adj = SparseAdjacency::build(mdp);

  DpSolution sol;
  sol.num_states = S_i;
  sol.num_actions = A_i;
  sol.values.assign(S, 0.0);
  sol.status.residual_history.reserve(
      static_cast<usize>(std::min<i64>(max_iterations, 1024)));

  // Gauss-Seidel Bellman optimality sweeps
  for (i64 iter = 1; iter <= max_iterations; ++iter) {
    Scalar delta = 0.0;
    for (StateId s = 0; s < S_i; ++s) {
      if (adj.is_terminal[static_cast<usize>(s)] != 0) {
        continue;
      }
      const Scalar old_v = sol.values[static_cast<usize>(s)];
      Scalar best_q = -std::numeric_limits<Scalar>::infinity();
      for (ActionId a = 0; a < A_i; ++a) {
        best_q = std::max(best_q, adj.compute_q(s, a, sol.values));
      }
      sol.values[static_cast<usize>(s)] = best_q;
      delta = std::max(delta, std::abs(best_q - old_v));
    }

    sol.status.iterations = iter;
    sol.status.final_bellman_residual = delta;
    sol.status.residual_history.push_back(delta);

    if (delta < theta) {
      sol.status.converged = true;
      break;
    }
  }

  populate_q_and_greedy_policy(adj, sol);
  sol.policy_probs.assign(S * A, 0.0);
  for (StateId s = 0; s < S_i; ++s) {
    const ActionId a = sol.policy[static_cast<usize>(s)];
    sol.policy_probs[static_cast<usize>(s) * A + static_cast<usize>(a)] = 1.0;
  }
  return sol;
}

StateExplanation explain_state(const env::TabularMDP &mdp,
                               const DpSolution &solution, StateId state,
                               Scalar branch_tol) {
  const i64 S_i = mdp.num_states();
  const i64 A_i = mdp.num_actions();
  core::check_index_bounds(state, S_i, "state");

  if (solution.num_states != S_i || solution.num_actions != A_i) {
    throw std::invalid_argument(
        "DpSolution dimensions do not match TabularMDP");
  }
  if (solution.values.size() != static_cast<usize>(S_i)) {
    throw std::invalid_argument("DpSolution values size mismatch");
  }

  const Scalar gamma = mdp.discount_factor();
  const bool is_term = mdp.is_terminal(state);
  const Scalar v_s = is_term ? 0.0 : solution.values[static_cast<usize>(state)];

  StateExplanation exp;
  exp.state = state;
  exp.state_value = v_s;
  exp.policy_action =
      solution.policy.empty() ? 0 : solution.policy[static_cast<usize>(state)];
  exp.actions.reserve(static_cast<usize>(A_i));

  Scalar best_q = -std::numeric_limits<Scalar>::infinity();
  ActionId best_a = 0;
  Scalar entropy = 0.0;

  for (ActionId a = 0; a < A_i; ++a) {
    ActionBreakdown ab;
    ab.action = a;
    ab.policy_prob =
        solution.policy_probs.empty()
            ? (a == exp.policy_action ? 1.0 : 0.0)
            : solution.policy_probs[static_cast<usize>(state * A_i + a)];

    if (ab.policy_prob > 1e-15) {
      entropy -= ab.policy_prob * std::log(ab.policy_prob);
    }

    if (is_term) {
      ab.q_value = 0.0;
    } else {
      const auto raw_branches = mdp.branches(state, a, branch_tol);
      ab.branches.reserve(raw_branches.size());
      Scalar q_sum = 0.0;
      for (const auto &b : raw_branches) {
        const Scalar v_next =
            mdp.is_terminal(b.next_state)
                ? 0.0
                : solution.values[static_cast<usize>(b.next_state)];
        const Scalar contrib = b.probability * (b.reward + gamma * v_next);
        q_sum += contrib;
        ab.branches.push_back(ActionContribution{
            .next_state = b.next_state,
            .probability = b.probability,
            .reward = b.reward,
            .next_state_value = v_next,
            .discounted_return = contrib,
        });
      }
      ab.q_value = q_sum;
    }

    ab.advantage = ab.q_value - v_s;
    if (ab.q_value > best_q + 1e-12) {
      best_q = ab.q_value;
      best_a = a;
    }
    exp.actions.push_back(std::move(ab));
  }

  exp.optimal_action = best_a;
  exp.policy_entropy = std::max<Scalar>(0.0, entropy);

  for (auto &ab : exp.actions) {
    ab.is_optimal = (!is_term && std::abs(ab.q_value - best_q) <= 1e-9);
  }

  std::ostringstream oss;
  if (is_term) {
    oss << "State " << state << " is an absorbing terminal state with V("
        << state << ") = 0.0.";
  } else {
    oss << "State " << state << " has V=" << v_s << "; greedy action=" << best_a
        << " (Q=" << best_q << ")"
        << ", policy action=" << exp.policy_action << ".";
  }
  exp.summary = oss.str();

  return exp;
}

} // namespace phala::dp
