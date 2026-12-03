// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 V SS Karthik

#pragma once

#include <span>
#include <vector>

#include "phala/core/types.hpp"
#include "phala/dp/dp_types.hpp"
#include "phala/env/tabular_mdp.hpp"

namespace phala::dp {

// Evaluate a given policy (deterministic actions of size S, or stochastic
// matrix of size S * A)
[[nodiscard]] DpSolution evaluate_policy(const env::TabularMDP &mdp,
                                         std::span<const Scalar> policy_probs,
                                         Scalar theta = 1e-9,
                                         i64 max_iterations = 10000);

[[nodiscard]] DpSolution
evaluate_deterministic_policy(const env::TabularMDP &mdp,
                              std::span<const ActionId> policy,
                              Scalar theta = 1e-9, i64 max_iterations = 10000);

// Exact Policy Iteration (alternates policy evaluation & greedy policy
// improvement)
[[nodiscard]] DpSolution policy_iteration(const env::TabularMDP &mdp,
                                          Scalar theta = 1e-9,
                                          i64 max_policy_iterations = 1000,
                                          i64 max_eval_iterations = 10000);

// Exact Value Iteration (Gauss-Seidel Bellman optimality sweeps)
[[nodiscard]] DpSolution value_iteration(const env::TabularMDP &mdp,
                                         Scalar theta = 1e-9,
                                         i64 max_iterations = 10000);

// White-box explanation of state value, action Q-values, advantages, and
// transition branches
[[nodiscard]] StateExplanation explain_state(const env::TabularMDP &mdp,
                                             const DpSolution &solution,
                                             StateId state,
                                             Scalar branch_tol = 1e-12);

} // namespace phala::dp
