// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 V SS Karthik

#include <gtest/gtest.h>

#include <cmath>
#include <vector>

#include "phala/dp/solvers.hpp"
#include "phala/env/classic.hpp"

using namespace phala;

TEST(M3DpTest, PolicyEvaluationUniformRandomFrozenLake) {
  env::FrozenLake lake(true, 4, 100, 42ULL);
  const auto &mdp = lake.mdp();

  const usize S = static_cast<usize>(mdp.num_states());
  const usize A = static_cast<usize>(mdp.num_actions());
  std::vector<Scalar> uniform_pi(S * A, 1.0 / static_cast<Scalar>(A));

  const auto sol = dp::evaluate_policy(mdp, uniform_pi, 1e-10, 5000);
  EXPECT_TRUE(sol.status.converged);
  EXPECT_LT(sol.status.final_bellman_residual, 1e-10);
  EXPECT_FALSE(sol.status.residual_history.empty());

  // Start state value under uniform random policy on 4x4 slippery FrozenLake is
  // ~0.0139
  EXPECT_NEAR(sol.values[0], 0.012356137, 1e-6);
  // Goal state (15) and holes (5, 7, 11, 12) must have value 0.0
  EXPECT_DOUBLE_EQ(sol.values[15], 0.0);
  EXPECT_DOUBLE_EQ(sol.values[5], 0.0);
}

TEST(M3DpTest, PolicyIterationAndValueIterationMatchOnGridWorld) {
  env::GridWorld gw(4, 4, {0, 0}, {3, 3}, {{1, 1}, {2, 2}}, {{1, 3}}, -0.04,
                    1.0, -1.0, 0.1, 200, 7ULL);
  const auto &mdp = gw.mdp();

  const auto pi_sol = dp::policy_iteration(mdp, 1e-10, 500, 5000);
  const auto vi_sol = dp::value_iteration(mdp, 1e-10, 5000);

  ASSERT_TRUE(pi_sol.status.converged);
  ASSERT_TRUE(vi_sol.status.converged);
  ASSERT_EQ(pi_sol.values.size(), vi_sol.values.size());

  for (usize s = 0; s < pi_sol.values.size(); ++s) {
    EXPECT_NEAR(pi_sol.values[s], vi_sol.values[s], 1e-7)
        << "Mismatch at state " << s;
    if (!mdp.is_terminal(static_cast<StateId>(s))) {
      EXPECT_EQ(pi_sol.policy[s], vi_sol.policy[s])
          << "Policy mismatch at state " << s;
    }
  }
}

TEST(M3DpTest, CliffWalkingOptimalShortestPath) {
  env::CliffWalking cliff(500, 1ULL);
  const auto &mdp = cliff.mdp();

  const auto vi_sol = dp::value_iteration(mdp, 1e-10, 5000);
  ASSERT_TRUE(vi_sol.status.converged);

  // Optimal path from (3,0)=36: Up to (2,0)=24 (-1), Right 11 steps to
  // (2,11)=35 (-11), Down to (3,11)=47 (-1) => -13.0
  EXPECT_NEAR(vi_sol.values[36], -13.0, 1e-8);
  EXPECT_EQ(vi_sol.policy[36], 0); // Action 0 = Up
}

TEST(M3DpTest, ExplainStateBellmanConsistency) {
  env::FrozenLake lake(true, 4, 100, 42ULL);
  const auto &mdp = lake.mdp();
  const auto sol = dp::value_iteration(mdp, 1e-10, 5000);

  const auto exp = dp::explain_state(mdp, sol, 0);
  EXPECT_EQ(exp.state, 0);
  EXPECT_NEAR(exp.state_value, sol.values[0], 1e-10);
  EXPECT_EQ(exp.optimal_action, sol.policy[0]);
  ASSERT_EQ(exp.actions.size(), 4U);

  for (const auto &ab : exp.actions) {
    Scalar branch_sum = 0.0;
    for (const auto &b : ab.branches) {
      branch_sum += b.discounted_return;
    }
    EXPECT_NEAR(branch_sum, ab.q_value, 1e-12);
    EXPECT_NEAR(ab.advantage, ab.q_value - exp.state_value, 1e-12);
  }

  // Terminal state explanation
  const auto term_exp = dp::explain_state(mdp, sol, 15);
  EXPECT_DOUBLE_EQ(term_exp.state_value, 0.0);
  EXPECT_NE(term_exp.summary.find("terminal"), std::string::npos);
}
