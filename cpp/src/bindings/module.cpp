// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 V SS Karthik

#include <nanobind/nanobind.h>
#include <nanobind/ndarray.h>
#include <nanobind/stl/pair.h>
#include <nanobind/stl/shared_ptr.h>
#include <nanobind/stl/string.h>
#include <nanobind/stl/string_view.h>
#include <nanobind/stl/vector.h>

#include <sstream>
#include <vector>

#include "phala/agents/agent_types.hpp"
#include "phala/agents/linear_agents.hpp"
#include "phala/agents/planning_agents.hpp"
#include "phala/agents/tabular_agents.hpp"
#include "phala/agents/trace_agents.hpp"
#include "phala/core/types.hpp"
#include "phala/core/version.hpp"
#include "phala/dp/dp_types.hpp"
#include "phala/dp/solvers.hpp"
#include "phala/env/classic.hpp"
#include "phala/env/continuous.hpp"
#include "phala/env/environment.hpp"
#include "phala/env/space.hpp"
#include "phala/env/tabular_mdp.hpp"
#include "phala/features/linear_features.hpp"
#include "phala/policies/policy.hpp"
#include "phala/random/rng.hpp"

namespace nb = nanobind;
using namespace nb::literals;
void bind_nn(nb::module_ &m);
void bind_replay(nb::module_ &m);

namespace {
template <typename AgentT, typename PyClassT>
void bind_common_tabular_agent_methods(PyClassT &cls) {
  cls.def("seed", &AgentT::seed, "new_seed"_a)
      .def("reset_parameters", &AgentT::reset_parameters)
      .def_prop_ro("num_states", &AgentT::num_states)
      .def_prop_ro("num_actions", &AgentT::num_actions)
      .def_prop_ro("discount_factor", &AgentT::discount_factor)
      .def_prop_ro("current_epsilon", &AgentT::current_epsilon)
      .def_prop_ro("epsilon_schedule", &AgentT::epsilon_schedule)
      .def_prop_ro("policy", &AgentT::policy)
      .def_prop_ro("history", &AgentT::history)
      .def("greedy_action", &AgentT::greedy_action, "state"_a)
      .def("select_action", &AgentT::select_action, "state"_a, "epsilon"_a)
      .def("select_policy_action", &AgentT::select_policy_action, "state"_a)
      .def("predict", &AgentT::predict, "state"_a, "deterministic"_a = true)
      .def("explain_state", &AgentT::explain_state, "state"_a)
      .def(
          "fit_mdp_env",
          [](AgentT &self, phala::env::MdpEnvironment &env, phala::i64 episodes,
             phala::i64 max_steps) { self.fit(env, episodes, max_steps); },
          "env"_a, "episodes"_a, "max_steps_per_episode"_a = 1000)
      .def(
          "fit_grid_world",
          [](AgentT &self, phala::env::GridWorld &env, phala::i64 episodes,
             phala::i64 max_steps) { self.fit(env, episodes, max_steps); },
          "env"_a, "episodes"_a, "max_steps_per_episode"_a = 1000)
      .def(
          "fit_frozen_lake",
          [](AgentT &self, phala::env::FrozenLake &env, phala::i64 episodes,
             phala::i64 max_steps) { self.fit(env, episodes, max_steps); },
          "env"_a, "episodes"_a, "max_steps_per_episode"_a = 1000)
      .def(
          "fit_cliff_walking",
          [](AgentT &self, phala::env::CliffWalking &env, phala::i64 episodes,
             phala::i64 max_steps) { self.fit(env, episodes, max_steps); },
          "env"_a, "episodes"_a, "max_steps_per_episode"_a = 1000)
      .def(
          "fit_bandit",
          [](AgentT &self, phala::env::MultiArmedBandit &env,
             phala::i64 episodes,
             phala::i64 max_steps) { self.fit(env, episodes, max_steps); },
          "env"_a, "episodes"_a, "max_steps_per_episode"_a = 1000)
      .def(
          "q_table_view",
          [](AgentT &self) {
            const phala::usize s = static_cast<phala::usize>(self.num_states());
            const phala::usize a =
                static_cast<phala::usize>(self.num_actions());
            phala::usize shape[2] = {s, a};
            return nb::ndarray<nb::numpy, const phala::Scalar, nb::ndim<2>>(
                self.q_table().data(), 2, shape, nb::handle());
          },
          nb::rv_policy::reference_internal)
      .def(
          "visit_counts_view",
          [](AgentT &self) {
            const phala::usize s = static_cast<phala::usize>(self.num_states());
            const phala::usize a =
                static_cast<phala::usize>(self.num_actions());
            phala::usize shape[2] = {s, a};
            return nb::ndarray<nb::numpy, const phala::i64, nb::ndim<2>>(
                self.visit_counts().data(), 2, shape, nb::handle());
          },
          nb::rv_policy::reference_internal);
}
} // namespace

NB_MODULE(_core, m) {
  m.doc() = "Phala C++20 computational core bindings";

  m.def("core_version", &phala::core_version,
        "Return the Phala C++ core version string.");
  m.def("cpp_version", &phala::core_version,
        "Return the Phala C++ core version string.");
  m.def("cpp_standard", &phala::cpp_standard,
        "Return the compiled C++ standard value.");

  // --- M1: Core Types & RNG ---

  nb::class_<phala::StepFlags>(m, "StepFlags")
      .def(nb::init<>())
      .def(nb::init<bool, bool>(), "terminated"_a = false,
           "truncated"_a = false)
      .def_rw("terminated", &phala::StepFlags::terminated)
      .def_rw("truncated", &phala::StepFlags::truncated)
      .def_prop_ro("done", &phala::StepFlags::done)
      .def("__eq__", [](const phala::StepFlags &a,
                        const phala::StepFlags &b) { return a == b; })
      .def("__repr__", [](const phala::StepFlags &f) {
        std::ostringstream oss;
        oss << "StepFlags(terminated=" << (f.terminated ? "True" : "False")
            << ", truncated=" << (f.truncated ? "True" : "False") << ")";
        return oss.str();
      });

  nb::class_<phala::DiscreteTransition>(m, "DiscreteTransition")
      .def(nb::init<>())
      .def(nb::init<phala::StateId, phala::ActionId, phala::Scalar,
                    phala::StateId, phala::StepFlags>(),
           "state"_a, "action"_a, "reward"_a, "next_state"_a,
           "flags"_a = phala::StepFlags{})
      .def_rw("state", &phala::DiscreteTransition::state)
      .def_rw("action", &phala::DiscreteTransition::action)
      .def_rw("reward", &phala::DiscreteTransition::reward)
      .def_rw("next_state", &phala::DiscreteTransition::next_state)
      .def_rw("flags", &phala::DiscreteTransition::flags)
      .def_prop_ro("done", &phala::DiscreteTransition::done)
      .def("__eq__", [](const phala::DiscreteTransition &a,
                        const phala::DiscreteTransition &b) { return a == b; })
      .def("__repr__", [](const phala::DiscreteTransition &t) {
        std::ostringstream oss;
        oss << "DiscreteTransition(state=" << t.state << ", action=" << t.action
            << ", reward=" << t.reward << ", next_state=" << t.next_state
            << ", terminated=" << (t.flags.terminated ? "True" : "False")
            << ", truncated=" << (t.flags.truncated ? "True" : "False") << ")";
        return oss.str();
      });

  nb::class_<phala::random::Rng>(m, "CppRng")
      .def(nb::init<phala::Seed>(),
           "seed"_a = phala::random::Rng::default_seed())
      .def("seed", &phala::random::Rng::seed, "new_seed"_a)
      .def_prop_ro("initial_seed", &phala::random::Rng::initial_seed)
      .def("spawn", &phala::random::Rng::spawn)
      .def("next_u64", &phala::random::Rng::next_u64)
      .def("uniform_int", &phala::random::Rng::uniform_int, "low"_a, "high"_a)
      .def("uniform_real", &phala::random::Rng::uniform_real, "low"_a = 0.0,
           "high"_a = 1.0)
      .def("normal", &phala::random::Rng::normal, "mean"_a = 0.0,
           "stddev"_a = 1.0)
      .def("bernoulli", &phala::random::Rng::bernoulli, "p"_a)
      .def(
          "categorical",
          [](phala::random::Rng &self,
             const std::vector<phala::Scalar> &weights) {
            return self.categorical(weights);
          },
          "weights"_a)
      .def_static("default_seed", &phala::random::Rng::default_seed);

  // --- M2: Spaces, TabularMDP & Classic Environments ---

  nb::class_<phala::env::DiscreteSpace>(m, "CppDiscreteSpace")
      .def(nb::init<phala::i64>(), "n"_a)
      .def_prop_ro("n", &phala::env::DiscreteSpace::n)
      .def("contains", &phala::env::DiscreteSpace::contains, "x"_a)
      .def("sample", &phala::env::DiscreteSpace::sample, "rng"_a)
      .def("__eq__", [](const phala::env::DiscreteSpace &a,
                        const phala::env::DiscreteSpace &b) { return a == b; });

  nb::class_<phala::env::BoxSpace>(m, "CppBoxSpace")
      .def(nb::init<std::vector<phala::Scalar>, std::vector<phala::Scalar>,
                    std::vector<phala::usize>>(),
           "low"_a, "high"_a, "shape"_a = std::vector<phala::usize>{})
      .def_prop_ro("low", &phala::env::BoxSpace::low)
      .def_prop_ro("high", &phala::env::BoxSpace::high)
      .def_prop_ro("shape", &phala::env::BoxSpace::shape)
      .def_prop_ro("size", &phala::env::BoxSpace::size)
      .def(
          "contains",
          [](const phala::env::BoxSpace &self,
             const std::vector<phala::Scalar> &x) { return self.contains(x); },
          "x"_a)
      .def("sample", &phala::env::BoxSpace::sample, "rng"_a);

  nb::class_<phala::env::DiscreteOutcome>(m, "DiscreteOutcome")
      .def(nb::init<>())
      .def_rw("next_state", &phala::env::DiscreteOutcome::next_state)
      .def_rw("reward", &phala::env::DiscreteOutcome::reward)
      .def_rw("flags", &phala::env::DiscreteOutcome::flags)
      .def_prop_ro("done", &phala::env::DiscreteOutcome::done);

  nb::class_<phala::env::TransitionBranch>(m, "TransitionBranch")
      .def_ro("next_state", &phala::env::TransitionBranch::next_state)
      .def_ro("probability", &phala::env::TransitionBranch::probability)
      .def_ro("reward", &phala::env::TransitionBranch::reward)
      .def("__repr__", [](const phala::env::TransitionBranch &b) {
        std::ostringstream oss;
        oss << "TransitionBranch(next_state=" << b.next_state
            << ", probability=" << b.probability << ", reward=" << b.reward
            << ")";
        return oss.str();
      });

  nb::class_<phala::env::TabularMDP>(m, "CppTabularMDP")
      .def(nb::init<phala::i64, phala::i64, std::vector<phala::Scalar>,
                    std::vector<phala::Scalar>, std::vector<phala::u8>,
                    std::vector<phala::Scalar>, phala::Scalar>(),
           "num_states"_a, "num_actions"_a, "transition_probs"_a, "rewards"_a,
           "terminal_mask"_a = std::vector<phala::u8>{},
           "initial_dist"_a = std::vector<phala::Scalar>{},
           "discount_factor"_a = 0.99)
      .def_prop_ro("num_states", &phala::env::TabularMDP::num_states)
      .def_prop_ro("num_actions", &phala::env::TabularMDP::num_actions)
      .def_prop_ro("discount_factor", &phala::env::TabularMDP::discount_factor)
      .def("is_terminal", &phala::env::TabularMDP::is_terminal, "state"_a)
      .def("prob", &phala::env::TabularMDP::prob, "s"_a, "a"_a, "s_next"_a)
      .def("reward", &phala::env::TabularMDP::reward, "s"_a, "a"_a, "s_next"_a)
      .def("expected_reward", &phala::env::TabularMDP::expected_reward, "s"_a,
           "a"_a)
      .def("branches", &phala::env::TabularMDP::branches, "s"_a, "a"_a,
           "tol"_a = 1e-12)
      .def(
          "probs_view",
          [](phala::env::TabularMDP &self) {
            const phala::usize s = static_cast<phala::usize>(self.num_states());
            const phala::usize a =
                static_cast<phala::usize>(self.num_actions());
            phala::usize shape[3] = {s, a, s};
            return nb::ndarray<nb::numpy, const phala::Scalar, nb::ndim<3>>(
                self.transition_probs().data(), 3, shape, nb::handle());
          },
          nb::rv_policy::reference_internal)
      .def(
          "rewards_view",
          [](phala::env::TabularMDP &self) {
            const phala::usize s = static_cast<phala::usize>(self.num_states());
            const phala::usize a =
                static_cast<phala::usize>(self.num_actions());
            phala::usize shape[3] = {s, a, s};
            return nb::ndarray<nb::numpy, const phala::Scalar, nb::ndim<3>>(
                self.rewards().data(), 3, shape, nb::handle());
          },
          nb::rv_policy::reference_internal)
      .def(
          "terminals_view",
          [](phala::env::TabularMDP &self) {
            const phala::usize s = static_cast<phala::usize>(self.num_states());
            phala::usize shape[1] = {s};
            return nb::ndarray<nb::numpy, const phala::u8, nb::ndim<1>>(
                self.terminal_mask().data(), 1, shape, nb::handle());
          },
          nb::rv_policy::reference_internal)
      .def(
          "initial_dist_view",
          [](phala::env::TabularMDP &self) {
            const phala::usize s = static_cast<phala::usize>(self.num_states());
            phala::usize shape[1] = {s};
            return nb::ndarray<nb::numpy, const phala::Scalar, nb::ndim<1>>(
                self.initial_dist().data(), 1, shape, nb::handle());
          },
          nb::rv_policy::reference_internal);

  nb::class_<phala::env::MdpEnvironment>(m, "CppMdpEnvironment")
      .def(nb::init<phala::env::TabularMDP, phala::i64, phala::Seed>(), "mdp"_a,
           "max_steps"_a = 1000, "seed"_a = phala::random::Rng::default_seed())
      .def("seed", &phala::env::MdpEnvironment::seed, "new_seed"_a)
      .def("reset", &phala::env::MdpEnvironment::reset)
      .def("step", &phala::env::MdpEnvironment::step, "action"_a)
      .def_prop_ro("num_states", &phala::env::MdpEnvironment::num_states)
      .def_prop_ro("num_actions", &phala::env::MdpEnvironment::num_actions)
      .def_prop_ro("current_state", &phala::env::MdpEnvironment::current_state)
      .def_prop_ro("elapsed_steps", &phala::env::MdpEnvironment::elapsed_steps)
      .def_prop_ro("max_steps", &phala::env::MdpEnvironment::max_steps)
      .def_prop_ro("mdp", &phala::env::MdpEnvironment::mdp,
                   nb::rv_policy::reference_internal);

  nb::class_<phala::env::MultiArmedBandit>(m, "CppMultiArmedBandit")
      .def(nb::init<std::vector<phala::Scalar>, phala::Scalar, phala::Seed>(),
           "arm_means"_a, "reward_stddev"_a = 1.0,
           "seed"_a = phala::random::Rng::default_seed())
      .def("seed", &phala::env::MultiArmedBandit::seed, "new_seed"_a)
      .def("reset", &phala::env::MultiArmedBandit::reset)
      .def("step", &phala::env::MultiArmedBandit::step, "action"_a)
      .def_prop_ro("num_states", &phala::env::MultiArmedBandit::num_states)
      .def_prop_ro("num_actions", &phala::env::MultiArmedBandit::num_actions)
      .def_prop_ro("current_state",
                   &phala::env::MultiArmedBandit::current_state)
      .def_prop_ro("arm_means", &phala::env::MultiArmedBandit::arm_means)
      .def_prop_ro("reward_stddev",
                   &phala::env::MultiArmedBandit::reward_stddev)
      .def_prop_ro("optimal_action",
                   &phala::env::MultiArmedBandit::optimal_action)
      .def_prop_ro("optimal_value",
                   &phala::env::MultiArmedBandit::optimal_value);

  nb::class_<phala::env::GridWorld>(m, "CppGridWorld")
      .def(nb::init<phala::i64, phala::i64, std::pair<phala::i64, phala::i64>,
                    std::pair<phala::i64, phala::i64>,
                    std::vector<std::pair<phala::i64, phala::i64>>,
                    std::vector<std::pair<phala::i64, phala::i64>>,
                    phala::Scalar, phala::Scalar, phala::Scalar, phala::Scalar,
                    phala::i64, phala::Seed>(),
           "rows"_a = 4, "cols"_a = 4,
           "start"_a = std::make_pair<phala::i64, phala::i64>(0, 0),
           "goal"_a = std::make_pair<phala::i64, phala::i64>(3, 3),
           "obstacles"_a = std::vector<std::pair<phala::i64, phala::i64>>{},
           "pits"_a = std::vector<std::pair<phala::i64, phala::i64>>{},
           "step_reward"_a = -0.04, "goal_reward"_a = 1.0,
           "pit_reward"_a = -1.0, "slip_prob"_a = 0.0, "max_steps"_a = 200,
           "seed"_a = phala::random::Rng::default_seed())
      .def("seed", &phala::env::GridWorld::seed, "new_seed"_a)
      .def("reset", &phala::env::GridWorld::reset)
      .def("step", &phala::env::GridWorld::step, "action"_a)
      .def_prop_ro("num_states", &phala::env::GridWorld::num_states)
      .def_prop_ro("num_actions", &phala::env::GridWorld::num_actions)
      .def_prop_ro("current_state", &phala::env::GridWorld::current_state)
      .def_prop_ro("rows", &phala::env::GridWorld::rows)
      .def_prop_ro("cols", &phala::env::GridWorld::cols)
      .def("coord_to_state", &phala::env::GridWorld::coord_to_state, "row"_a,
           "col"_a)
      .def("state_to_coord", &phala::env::GridWorld::state_to_coord, "state"_a)
      .def_prop_ro("mdp", &phala::env::GridWorld::mdp,
                   nb::rv_policy::reference_internal);

  nb::class_<phala::env::FrozenLake>(m, "CppFrozenLake")
      .def(nb::init<bool, phala::i64, phala::i64, phala::Seed>(),
           "is_slippery"_a = true, "map_size"_a = 4, "max_steps"_a = 100,
           "seed"_a = phala::random::Rng::default_seed())
      .def("seed", &phala::env::FrozenLake::seed, "new_seed"_a)
      .def("reset", &phala::env::FrozenLake::reset)
      .def("step", &phala::env::FrozenLake::step, "action"_a)
      .def_prop_ro("num_states", &phala::env::FrozenLake::num_states)
      .def_prop_ro("num_actions", &phala::env::FrozenLake::num_actions)
      .def_prop_ro("current_state", &phala::env::FrozenLake::current_state)
      .def_prop_ro("rows", &phala::env::FrozenLake::rows)
      .def_prop_ro("cols", &phala::env::FrozenLake::cols)
      .def_prop_ro("is_slippery", &phala::env::FrozenLake::is_slippery)
      .def_prop_ro("mdp", &phala::env::FrozenLake::mdp,
                   nb::rv_policy::reference_internal);

  nb::class_<phala::env::CliffWalking>(m, "CppCliffWalking")
      .def(nb::init<phala::i64, phala::Seed>(), "max_steps"_a = 500,
           "seed"_a = phala::random::Rng::default_seed())
      .def("seed", &phala::env::CliffWalking::seed, "new_seed"_a)
      .def("reset", &phala::env::CliffWalking::reset)
      .def("step", &phala::env::CliffWalking::step, "action"_a)
      .def_prop_ro("num_states", &phala::env::CliffWalking::num_states)
      .def_prop_ro("num_actions", &phala::env::CliffWalking::num_actions)
      .def_prop_ro("current_state", &phala::env::CliffWalking::current_state)
      .def_prop_ro("rows", &phala::env::CliffWalking::rows)
      .def_prop_ro("cols", &phala::env::CliffWalking::cols)
      .def_prop_ro("mdp", &phala::env::CliffWalking::mdp,
                   nb::rv_policy::reference_internal);

  nb::class_<phala::dp::SolverStatus>(m, "CppSolverStatus")
      .def_ro("converged", &phala::dp::SolverStatus::converged)
      .def_ro("iterations", &phala::dp::SolverStatus::iterations)
      .def_ro("final_bellman_residual",
              &phala::dp::SolverStatus::final_bellman_residual)
      .def_ro("residual_history", &phala::dp::SolverStatus::residual_history);

  nb::class_<phala::dp::ActionContribution>(m, "CppActionContribution")
      .def_ro("next_state", &phala::dp::ActionContribution::next_state)
      .def_ro("probability", &phala::dp::ActionContribution::probability)
      .def_ro("reward", &phala::dp::ActionContribution::reward)
      .def_ro("next_state_value",
              &phala::dp::ActionContribution::next_state_value)
      .def_ro("discounted_return",
              &phala::dp::ActionContribution::discounted_return);

  nb::class_<phala::dp::ActionBreakdown>(m, "CppActionBreakdown")
      .def_ro("action", &phala::dp::ActionBreakdown::action)
      .def_ro("q_value", &phala::dp::ActionBreakdown::q_value)
      .def_ro("advantage", &phala::dp::ActionBreakdown::advantage)
      .def_ro("policy_prob", &phala::dp::ActionBreakdown::policy_prob)
      .def_ro("is_optimal", &phala::dp::ActionBreakdown::is_optimal)
      .def_ro("branches", &phala::dp::ActionBreakdown::branches);

  nb::class_<phala::dp::StateExplanation>(m, "CppStateExplanation")
      .def_ro("state", &phala::dp::StateExplanation::state)
      .def_ro("state_value", &phala::dp::StateExplanation::state_value)
      .def_ro("optimal_action", &phala::dp::StateExplanation::optimal_action)
      .def_ro("policy_action", &phala::dp::StateExplanation::policy_action)
      .def_ro("policy_entropy", &phala::dp::StateExplanation::policy_entropy)
      .def_ro("actions", &phala::dp::StateExplanation::actions)
      .def_ro("summary", &phala::dp::StateExplanation::summary);

  nb::class_<phala::dp::DpSolution>(m, "CppDpSolution")
      .def_ro("num_states", &phala::dp::DpSolution::num_states)
      .def_ro("num_actions", &phala::dp::DpSolution::num_actions)
      .def_ro("status", &phala::dp::DpSolution::status)
      .def(
          "values_view",
          [](phala::dp::DpSolution &self) {
            const phala::usize s = static_cast<phala::usize>(self.num_states);
            phala::usize shape[1] = {s};
            return nb::ndarray<nb::numpy, const phala::Scalar, nb::ndim<1>>(
                self.values.data(), 1, shape, nb::handle());
          },
          nb::rv_policy::reference_internal)
      .def(
          "q_values_view",
          [](phala::dp::DpSolution &self) {
            const phala::usize s = static_cast<phala::usize>(self.num_states);
            const phala::usize a = static_cast<phala::usize>(self.num_actions);
            phala::usize shape[2] = {s, a};
            return nb::ndarray<nb::numpy, const phala::Scalar, nb::ndim<2>>(
                self.q_values.data(), 2, shape, nb::handle());
          },
          nb::rv_policy::reference_internal)
      .def(
          "policy_view",
          [](phala::dp::DpSolution &self) {
            const phala::usize s = static_cast<phala::usize>(self.num_states);
            phala::usize shape[1] = {s};
            return nb::ndarray<nb::numpy, const phala::ActionId, nb::ndim<1>>(
                self.policy.data(), 1, shape, nb::handle());
          },
          nb::rv_policy::reference_internal)
      .def(
          "policy_probs_view",
          [](phala::dp::DpSolution &self) {
            const phala::usize s = static_cast<phala::usize>(self.num_states);
            const phala::usize a = static_cast<phala::usize>(self.num_actions);
            phala::usize shape[2] = {s, a};
            return nb::ndarray<nb::numpy, const phala::Scalar, nb::ndim<2>>(
                self.policy_probs.data(), 2, shape, nb::handle());
          },
          nb::rv_policy::reference_internal);

  m.def(
      "cpp_evaluate_policy",
      [](const phala::env::TabularMDP &mdp,
         const std::vector<phala::Scalar> &policy_probs, phala::Scalar theta,
         phala::i64 max_iterations) {
        return phala::dp::evaluate_policy(mdp, policy_probs, theta,
                                          max_iterations);
      },
      "mdp"_a, "policy_probs"_a, "theta"_a = 1e-9, "max_iterations"_a = 10000);

  m.def(
      "cpp_evaluate_deterministic_policy",
      [](const phala::env::TabularMDP &mdp,
         const std::vector<phala::ActionId> &policy, phala::Scalar theta,
         phala::i64 max_iterations) {
        return phala::dp::evaluate_deterministic_policy(mdp, policy, theta,
                                                        max_iterations);
      },
      "mdp"_a, "policy"_a, "theta"_a = 1e-9, "max_iterations"_a = 10000);

  m.def("cpp_policy_iteration", &phala::dp::policy_iteration, "mdp"_a,
        "theta"_a = 1e-9, "max_policy_iterations"_a = 1000,
        "max_eval_iterations"_a = 10000);

  m.def("cpp_value_iteration", &phala::dp::value_iteration, "mdp"_a,
        "theta"_a = 1e-9, "max_iterations"_a = 10000);

  m.def("cpp_explain_state", &phala::dp::explain_state, "mdp"_a, "solution"_a,
        "state"_a, "branch_tol"_a = 1e-12);

  // --- M4: Model-Free Tabular Control Agents ---

  nb::enum_<phala::agents::DecayMode>(m, "CppDecayMode")
      .value("Exponential", phala::agents::DecayMode::Exponential)
      .value("Linear", phala::agents::DecayMode::Linear);

  nb::class_<phala::agents::EpsilonSchedule>(m, "CppEpsilonSchedule")
      .def(nb::init<>())
      .def(
          "__init__",
          [](phala::agents::EpsilonSchedule *self,
             phala::Scalar initial_epsilon, phala::Scalar min_epsilon,
             phala::Scalar decay_rate, phala::agents::DecayMode mode,
             phala::i64 decay_steps) {
            new (self) phala::agents::EpsilonSchedule{
                .initial_epsilon = initial_epsilon,
                .min_epsilon = min_epsilon,
                .decay_rate = decay_rate,
                .mode = mode,
                .decay_steps = decay_steps,
            };
            self->validate();
          },
          "initial_epsilon"_a = 1.0, "min_epsilon"_a = 0.05,
          "decay_rate"_a = 0.995,
          "mode"_a = phala::agents::DecayMode::Exponential,
          "decay_steps"_a = 1000)
      .def_rw("initial_epsilon",
              &phala::agents::EpsilonSchedule::initial_epsilon)
      .def_rw("min_epsilon", &phala::agents::EpsilonSchedule::min_epsilon)
      .def_rw("decay_rate", &phala::agents::EpsilonSchedule::decay_rate)
      .def_rw("mode", &phala::agents::EpsilonSchedule::mode)
      .def_rw("decay_steps", &phala::agents::EpsilonSchedule::decay_steps)
      .def("value_at", &phala::agents::EpsilonSchedule::value_at, "episode"_a);

  nb::class_<phala::agents::TrainingHistory>(m, "CppTrainingHistory")
      .def_ro("episode_returns",
              &phala::agents::TrainingHistory::episode_returns)
      .def_ro("episode_lengths",
              &phala::agents::TrainingHistory::episode_lengths)
      .def_ro("epsilons", &phala::agents::TrainingHistory::epsilons)
      .def_ro("mean_td_errors",
              &phala::agents::TrainingHistory::mean_td_errors);

  nb::class_<phala::agents::TabularActionInfo>(m, "CppTabularActionInfo")
      .def_ro("action", &phala::agents::TabularActionInfo::action)
      .def_ro("q_value", &phala::agents::TabularActionInfo::q_value)
      .def_ro("q_value_b", &phala::agents::TabularActionInfo::q_value_b)
      .def_ro("advantage", &phala::agents::TabularActionInfo::advantage)
      .def_ro("visit_count", &phala::agents::TabularActionInfo::visit_count)
      .def_ro("policy_prob", &phala::agents::TabularActionInfo::policy_prob)
      .def_ro("is_greedy", &phala::agents::TabularActionInfo::is_greedy);

  nb::class_<phala::agents::TabularStateExplanation>(
      m, "CppTabularStateExplanation")
      .def_ro("state", &phala::agents::TabularStateExplanation::state)
      .def_ro("state_value",
              &phala::agents::TabularStateExplanation::state_value)
      .def_ro("greedy_action",
              &phala::agents::TabularStateExplanation::greedy_action)
      .def_ro("policy_entropy",
              &phala::agents::TabularStateExplanation::policy_entropy)
      .def_ro("total_visits",
              &phala::agents::TabularStateExplanation::total_visits)
      .def_ro("uncertainty_score",
              &phala::agents::TabularStateExplanation::uncertainty_score)
      .def_ro("actions", &phala::agents::TabularStateExplanation::actions)
      .def_ro("summary", &phala::agents::TabularStateExplanation::summary);

  auto mc_cls =
      nb::class_<phala::agents::MonteCarloAgent>(m, "CppMonteCarloAgent")
          .def(
              nb::init<phala::i64, phala::i64, phala::Scalar, bool,
                       phala::Scalar, phala::agents::EpsilonSchedule,
                       phala::Seed, std::shared_ptr<phala::policies::Policy>>(),
              "num_states"_a, "num_actions"_a, "discount_factor"_a = 0.99,
              "first_visit"_a = true, "step_size"_a = -1.0,
              "schedule"_a = phala::agents::EpsilonSchedule{},
              "seed"_a = phala::random::Rng::default_seed(),
              "policy"_a = nullptr)
          .def_prop_ro("first_visit",
                       &phala::agents::MonteCarloAgent::first_visit)
          .def_prop_ro("step_size", &phala::agents::MonteCarloAgent::step_size)
          .def(
              "update_episode",
              [](phala::agents::MonteCarloAgent &self,
                 const std::vector<phala::DiscreteTransition> &trajectory) {
                return self.update_episode(trajectory);
              },
              "trajectory"_a);
  bind_common_tabular_agent_methods<phala::agents::MonteCarloAgent>(mc_cls);

  auto off_mc_cls =
      nb::class_<phala::agents::OffPolicyMonteCarloAgent>(
          m, "CppOffPolicyMonteCarloAgent")
          .def(nb::init<phala::i64, phala::i64, phala::Scalar, bool,
                        phala::agents::EpsilonSchedule, phala::Seed,
                        std::shared_ptr<phala::policies::Policy>>(),
               "num_states"_a, "num_actions"_a, "discount_factor"_a = 0.99,
               "weighted"_a = true,
               "schedule"_a = phala::agents::EpsilonSchedule{},
               "seed"_a = phala::random::Rng::default_seed(),
               "policy"_a = nullptr)
          .def_prop_ro("weighted",
                       &phala::agents::OffPolicyMonteCarloAgent::weighted)
          .def(
              "update_episode",
              [](phala::agents::OffPolicyMonteCarloAgent &self,
                 const std::vector<phala::DiscreteTransition> &trajectory) {
                return self.update_episode(trajectory);
              },
              "trajectory"_a)
          .def(
              "cumulative_weights_view",
              [](phala::agents::OffPolicyMonteCarloAgent &self) {
                const phala::usize s =
                    static_cast<phala::usize>(self.num_states());
                const phala::usize a =
                    static_cast<phala::usize>(self.num_actions());
                phala::usize shape[2] = {s, a};
                return nb::ndarray<nb::numpy, const phala::Scalar, nb::ndim<2>>(
                    self.cumulative_weights().data(), 2, shape, nb::handle());
              },
              nb::rv_policy::reference_internal);
  bind_common_tabular_agent_methods<phala::agents::OffPolicyMonteCarloAgent>(
      off_mc_cls);

  auto sarsa_cls =
      nb::class_<phala::agents::SarsaAgent>(m, "CppSarsaAgent")
          .def(nb::init<phala::i64, phala::i64, phala::Scalar, phala::Scalar,
                        phala::agents::EpsilonSchedule, phala::Seed,
                        std::shared_ptr<phala::policies::Policy>>(),
               "num_states"_a, "num_actions"_a, "learning_rate"_a = 0.1,
               "discount_factor"_a = 0.99,
               "schedule"_a = phala::agents::EpsilonSchedule{},
               "seed"_a = phala::random::Rng::default_seed(),
               "policy"_a = nullptr)
          .def_prop_ro("learning_rate",
                       &phala::agents::SarsaAgent::learning_rate)
          .def("update_step", &phala::agents::SarsaAgent::update_step, "s"_a,
               "a"_a, "reward"_a, "s_next"_a, "a_next"_a, "flags"_a);
  bind_common_tabular_agent_methods<phala::agents::SarsaAgent>(sarsa_cls);

  auto q_cls =
      nb::class_<phala::agents::QLearningAgent>(m, "CppQLearningAgent")
          .def(nb::init<phala::i64, phala::i64, phala::Scalar, phala::Scalar,
                        phala::agents::EpsilonSchedule, phala::Seed,
                        std::shared_ptr<phala::policies::Policy>>(),
               "num_states"_a, "num_actions"_a, "learning_rate"_a = 0.1,
               "discount_factor"_a = 0.99,
               "schedule"_a = phala::agents::EpsilonSchedule{},
               "seed"_a = phala::random::Rng::default_seed(),
               "policy"_a = nullptr)
          .def_prop_ro("learning_rate",
                       &phala::agents::QLearningAgent::learning_rate)
          .def("update_step", &phala::agents::QLearningAgent::update_step,
               "s"_a, "a"_a, "reward"_a, "s_next"_a, "flags"_a);
  bind_common_tabular_agent_methods<phala::agents::QLearningAgent>(q_cls);

  auto esarsa_cls =
      nb::class_<phala::agents::ExpectedSarsaAgent>(m, "CppExpectedSarsaAgent")
          .def(nb::init<phala::i64, phala::i64, phala::Scalar, phala::Scalar,
                        phala::agents::EpsilonSchedule, phala::Seed,
                        std::shared_ptr<phala::policies::Policy>>(),
               "num_states"_a, "num_actions"_a, "learning_rate"_a = 0.1,
               "discount_factor"_a = 0.99,
               "schedule"_a = phala::agents::EpsilonSchedule{},
               "seed"_a = phala::random::Rng::default_seed(),
               "policy"_a = nullptr)
          .def_prop_ro("learning_rate",
                       &phala::agents::ExpectedSarsaAgent::learning_rate)
          .def("update_step", &phala::agents::ExpectedSarsaAgent::update_step,
               "s"_a, "a"_a, "reward"_a, "s_next"_a, "flags"_a,
               "policy_epsilon"_a = -1.0);
  bind_common_tabular_agent_methods<phala::agents::ExpectedSarsaAgent>(
      esarsa_cls);

  auto dbl_q_cls =
      nb::class_<phala::agents::DoubleQLearningAgent>(m,
                                                      "CppDoubleQLearningAgent")
          .def(nb::init<phala::i64, phala::i64, phala::Scalar, phala::Scalar,
                        phala::agents::EpsilonSchedule, phala::Seed,
                        std::shared_ptr<phala::policies::Policy>>(),
               "num_states"_a, "num_actions"_a, "learning_rate"_a = 0.1,
               "discount_factor"_a = 0.99,
               "schedule"_a = phala::agents::EpsilonSchedule{},
               "seed"_a = phala::random::Rng::default_seed(),
               "policy"_a = nullptr)
          .def_prop_ro("learning_rate",
                       &phala::agents::DoubleQLearningAgent::learning_rate)
          .def("update_step", &phala::agents::DoubleQLearningAgent::update_step,
               "s"_a, "a"_a, "reward"_a, "s_next"_a, "flags"_a)
          .def(
              "q_table_a_view",
              [](phala::agents::DoubleQLearningAgent &self) {
                const phala::usize s =
                    static_cast<phala::usize>(self.num_states());
                const phala::usize a =
                    static_cast<phala::usize>(self.num_actions());
                phala::usize shape[2] = {s, a};
                return nb::ndarray<nb::numpy, const phala::Scalar, nb::ndim<2>>(
                    self.q_table_a().data(), 2, shape, nb::handle());
              },
              nb::rv_policy::reference_internal)
          .def(
              "q_table_b_view",
              [](phala::agents::DoubleQLearningAgent &self) {
                const phala::usize s =
                    static_cast<phala::usize>(self.num_states());
                const phala::usize a =
                    static_cast<phala::usize>(self.num_actions());
                phala::usize shape[2] = {s, a};
                return nb::ndarray<nb::numpy, const phala::Scalar, nb::ndim<2>>(
                    self.q_table_b().data(), 2, shape, nb::handle());
              },
              nb::rv_policy::reference_internal);
  bind_common_tabular_agent_methods<phala::agents::DoubleQLearningAgent>(
      dbl_q_cls);

  nb::class_<phala::agents::LearnedTransitionInfo>(m,
                                                   "CppLearnedTransitionInfo")
      .def_ro("action", &phala::agents::LearnedTransitionInfo::action)
      .def_ro("known", &phala::agents::LearnedTransitionInfo::known)
      .def_ro("next_state", &phala::agents::LearnedTransitionInfo::next_state)
      .def_ro("reward", &phala::agents::LearnedTransitionInfo::reward)
      .def_ro("terminated", &phala::agents::LearnedTransitionInfo::terminated);

  nb::class_<phala::agents::DynaQStateExplanation>(m,
                                                   "CppDynaQStateExplanation")
      .def_ro("base", &phala::agents::DynaQStateExplanation::base)
      .def_ro("model_predictions",
              &phala::agents::DynaQStateExplanation::model_predictions);

  auto nstep_cls =
      nb::class_<phala::agents::NStepSarsaAgent>(m, "CppNStepSarsaAgent")
          .def(
              nb::init<phala::i64, phala::i64, phala::i64, phala::Scalar,
                       phala::Scalar, phala::agents::EpsilonSchedule,
                       phala::Seed, std::shared_ptr<phala::policies::Policy>>(),
              "num_states"_a, "num_actions"_a, "n_steps"_a = 4,
              "learning_rate"_a = 0.1, "discount_factor"_a = 0.99,
              "schedule"_a = phala::agents::EpsilonSchedule{},
              "seed"_a = phala::random::Rng::default_seed(),
              "policy"_a = nullptr)
          .def_prop_ro("n_steps", &phala::agents::NStepSarsaAgent::n_steps)
          .def_prop_ro("learning_rate",
                       &phala::agents::NStepSarsaAgent::learning_rate)
          .def(
              "update_episode",
              [](phala::agents::NStepSarsaAgent &self,
                 const std::vector<phala::DiscreteTransition> &trajectory,
                 phala::ActionId terminal_next_action) {
                return self.update_episode(trajectory, terminal_next_action);
              },
              "trajectory"_a, "terminal_next_action"_a = 0);
  bind_common_tabular_agent_methods<phala::agents::NStepSarsaAgent>(nstep_cls);

  auto dyna_cls =
      nb::class_<phala::agents::DynaQAgent>(m, "CppDynaQAgent")
          .def(
              nb::init<phala::i64, phala::i64, phala::i64, phala::Scalar,
                       phala::Scalar, phala::agents::EpsilonSchedule,
                       phala::Seed, std::shared_ptr<phala::policies::Policy>>(),
              "num_states"_a, "num_actions"_a, "planning_steps"_a = 10,
              "learning_rate"_a = 0.1, "discount_factor"_a = 0.99,
              "schedule"_a = phala::agents::EpsilonSchedule{},
              "seed"_a = phala::random::Rng::default_seed(),
              "policy"_a = nullptr)
          .def_prop_ro("planning_steps",
                       &phala::agents::DynaQAgent::planning_steps)
          .def_prop_ro("learning_rate",
                       &phala::agents::DynaQAgent::learning_rate)
          .def_prop_ro("observed_pair_count",
                       &phala::agents::DynaQAgent::observed_pair_count)
          .def("update_step", &phala::agents::DynaQAgent::update_step, "s"_a,
               "a"_a, "reward"_a, "s_next"_a, "flags"_a)
          .def("explain_dyna_state",
               &phala::agents::DynaQAgent::explain_dyna_state, "state"_a)
          .def(
              "model_known_view",
              [](phala::agents::DynaQAgent &self) {
                const phala::usize s =
                    static_cast<phala::usize>(self.num_states());
                const phala::usize a =
                    static_cast<phala::usize>(self.num_actions());
                phala::usize shape[2] = {s, a};
                return nb::ndarray<nb::numpy, const phala::u8, nb::ndim<2>>(
                    self.model_known().data(), 2, shape, nb::handle());
              },
              nb::rv_policy::reference_internal)
          .def(
              "model_next_state_view",
              [](phala::agents::DynaQAgent &self) {
                const phala::usize s =
                    static_cast<phala::usize>(self.num_states());
                const phala::usize a =
                    static_cast<phala::usize>(self.num_actions());
                phala::usize shape[2] = {s, a};
                return nb::ndarray<nb::numpy, const phala::StateId,
                                   nb::ndim<2>>(self.model_next_state().data(),
                                                2, shape, nb::handle());
              },
              nb::rv_policy::reference_internal)
          .def(
              "model_reward_view",
              [](phala::agents::DynaQAgent &self) {
                const phala::usize s =
                    static_cast<phala::usize>(self.num_states());
                const phala::usize a =
                    static_cast<phala::usize>(self.num_actions());
                phala::usize shape[2] = {s, a};
                return nb::ndarray<nb::numpy, const phala::Scalar, nb::ndim<2>>(
                    self.model_reward().data(), 2, shape, nb::handle());
              },
              nb::rv_policy::reference_internal)
          .def(
              "model_terminated_view",
              [](phala::agents::DynaQAgent &self) {
                const phala::usize s =
                    static_cast<phala::usize>(self.num_states());
                const phala::usize a =
                    static_cast<phala::usize>(self.num_actions());
                phala::usize shape[2] = {s, a};
                return nb::ndarray<nb::numpy, const phala::u8, nb::ndim<2>>(
                    self.model_terminated().data(), 2, shape, nb::handle());
              },
              nb::rv_policy::reference_internal);
  bind_common_tabular_agent_methods<phala::agents::DynaQAgent>(dyna_cls);

  // --- M8: Prioritized Sweeping & Eligibility Traces ---

  auto ps_cls =
      nb::class_<phala::agents::PrioritizedSweepingAgent>(
          m, "CppPrioritizedSweepingAgent")
          .def(nb::init<phala::i64, phala::i64, phala::i64, phala::Scalar,
                        phala::Scalar, phala::Scalar,
                        phala::agents::EpsilonSchedule, phala::Seed,
                        std::shared_ptr<phala::policies::Policy>>(),
               "num_states"_a, "num_actions"_a, "planning_steps"_a = 10,
               "priority_threshold"_a = 1e-4, "learning_rate"_a = 0.1,
               "discount_factor"_a = 0.99,
               "schedule"_a = phala::agents::EpsilonSchedule{},
               "seed"_a = phala::random::Rng::default_seed(),
               "policy"_a = nullptr)
          .def_prop_ro("planning_steps",
                       &phala::agents::PrioritizedSweepingAgent::planning_steps)
          .def_prop_ro(
              "priority_threshold",
              &phala::agents::PrioritizedSweepingAgent::priority_threshold)
          .def_prop_ro("learning_rate",
                       &phala::agents::PrioritizedSweepingAgent::learning_rate)
          .def_prop_ro(
              "observed_pair_count",
              &phala::agents::PrioritizedSweepingAgent::observed_pair_count)
          .def_prop_ro("queue_size",
                       &phala::agents::PrioritizedSweepingAgent::queue_size)
          .def("update_step",
               &phala::agents::PrioritizedSweepingAgent::update_step, "s"_a,
               "a"_a, "reward"_a, "s_next"_a, "flags"_a)
          .def("explain_dyna_state",
               &phala::agents::PrioritizedSweepingAgent::explain_dyna_state,
               "state"_a)
          .def(
              "model_known_view",
              [](phala::agents::PrioritizedSweepingAgent &self) {
                const phala::usize s =
                    static_cast<phala::usize>(self.num_states());
                const phala::usize a =
                    static_cast<phala::usize>(self.num_actions());
                phala::usize shape[2] = {s, a};
                return nb::ndarray<nb::numpy, const phala::u8, nb::ndim<2>>(
                    self.model_known().data(), 2, shape, nb::handle());
              },
              nb::rv_policy::reference_internal)
          .def(
              "model_next_state_view",
              [](phala::agents::PrioritizedSweepingAgent &self) {
                const phala::usize s =
                    static_cast<phala::usize>(self.num_states());
                const phala::usize a =
                    static_cast<phala::usize>(self.num_actions());
                phala::usize shape[2] = {s, a};
                return nb::ndarray<nb::numpy, const phala::StateId,
                                   nb::ndim<2>>(self.model_next_state().data(),
                                                2, shape, nb::handle());
              },
              nb::rv_policy::reference_internal)
          .def(
              "model_reward_view",
              [](phala::agents::PrioritizedSweepingAgent &self) {
                const phala::usize s =
                    static_cast<phala::usize>(self.num_states());
                const phala::usize a =
                    static_cast<phala::usize>(self.num_actions());
                phala::usize shape[2] = {s, a};
                return nb::ndarray<nb::numpy, const phala::Scalar, nb::ndim<2>>(
                    self.model_reward().data(), 2, shape, nb::handle());
              },
              nb::rv_policy::reference_internal)
          .def(
              "model_terminated_view",
              [](phala::agents::PrioritizedSweepingAgent &self) {
                const phala::usize s =
                    static_cast<phala::usize>(self.num_states());
                const phala::usize a =
                    static_cast<phala::usize>(self.num_actions());
                phala::usize shape[2] = {s, a};
                return nb::ndarray<nb::numpy, const phala::u8, nb::ndim<2>>(
                    self.model_terminated().data(), 2, shape, nb::handle());
              },
              nb::rv_policy::reference_internal);
  bind_common_tabular_agent_methods<phala::agents::PrioritizedSweepingAgent>(
      ps_cls);

  nb::enum_<phala::agents::TraceMode>(m, "CppTraceMode")
      .value("Accumulating", phala::agents::TraceMode::Accumulating)
      .value("Replacing", phala::agents::TraceMode::Replacing);

  auto sarsa_lambda_cls =
      nb::class_<phala::agents::SarsaLambdaAgent>(m, "CppSarsaLambdaAgent")
          .def(nb::init<phala::i64, phala::i64, phala::Scalar, phala::Scalar,
                        phala::Scalar, phala::agents::TraceMode,
                        phala::agents::EpsilonSchedule, phala::Seed,
                        std::shared_ptr<phala::policies::Policy>>(),
               "num_states"_a, "num_actions"_a, "learning_rate"_a = 0.1,
               "discount_factor"_a = 0.99, "lambda"_a = 0.8,
               "trace_mode"_a = phala::agents::TraceMode::Accumulating,
               "schedule"_a = phala::agents::EpsilonSchedule{},
               "seed"_a = phala::random::Rng::default_seed(),
               "policy"_a = nullptr)
          .def("reset_traces", &phala::agents::SarsaLambdaAgent::reset_traces)
          .def_prop_ro("learning_rate",
                       &phala::agents::SarsaLambdaAgent::learning_rate)
          .def_prop_ro("lambda_", &phala::agents::SarsaLambdaAgent::lambda)
          .def_prop_ro("trace_mode",
                       &phala::agents::SarsaLambdaAgent::trace_mode)
          .def_prop_ro("active_trace_count",
                       &phala::agents::SarsaLambdaAgent::active_trace_count)
          .def("update_step", &phala::agents::SarsaLambdaAgent::update_step,
               "s"_a, "a"_a, "reward"_a, "s_next"_a, "a_next"_a, "flags"_a)
          .def(
              "eligibility_traces_view",
              [](phala::agents::SarsaLambdaAgent &self) {
                const phala::usize s =
                    static_cast<phala::usize>(self.num_states());
                const phala::usize a =
                    static_cast<phala::usize>(self.num_actions());
                phala::usize shape[2] = {s, a};
                return nb::ndarray<nb::numpy, const phala::Scalar, nb::ndim<2>>(
                    self.eligibility_traces().data(), 2, shape, nb::handle());
              },
              nb::rv_policy::reference_internal);
  bind_common_tabular_agent_methods<phala::agents::SarsaLambdaAgent>(
      sarsa_lambda_cls);

  auto watkins_lambda_cls =
      nb::class_<phala::agents::WatkinsQLambdaAgent>(m,
                                                     "CppWatkinsQLambdaAgent")
          .def(nb::init<phala::i64, phala::i64, phala::Scalar, phala::Scalar,
                        phala::Scalar, phala::agents::TraceMode,
                        phala::agents::EpsilonSchedule, phala::Seed,
                        std::shared_ptr<phala::policies::Policy>>(),
               "num_states"_a, "num_actions"_a, "learning_rate"_a = 0.1,
               "discount_factor"_a = 0.99, "lambda"_a = 0.8,
               "trace_mode"_a = phala::agents::TraceMode::Accumulating,
               "schedule"_a = phala::agents::EpsilonSchedule{},
               "seed"_a = phala::random::Rng::default_seed(),
               "policy"_a = nullptr)
          .def("reset_traces",
               &phala::agents::WatkinsQLambdaAgent::reset_traces)
          .def_prop_ro("learning_rate",
                       &phala::agents::WatkinsQLambdaAgent::learning_rate)
          .def_prop_ro("lambda_", &phala::agents::WatkinsQLambdaAgent::lambda)
          .def_prop_ro("trace_mode",
                       &phala::agents::WatkinsQLambdaAgent::trace_mode)
          .def_prop_ro("active_trace_count",
                       &phala::agents::WatkinsQLambdaAgent::active_trace_count)
          .def("update_step", &phala::agents::WatkinsQLambdaAgent::update_step,
               "s"_a, "a"_a, "reward"_a, "s_next"_a, "a_next"_a, "flags"_a)
          .def(
              "eligibility_traces_view",
              [](phala::agents::WatkinsQLambdaAgent &self) {
                const phala::usize s =
                    static_cast<phala::usize>(self.num_states());
                const phala::usize a =
                    static_cast<phala::usize>(self.num_actions());
                phala::usize shape[2] = {s, a};
                return nb::ndarray<nb::numpy, const phala::Scalar, nb::ndim<2>>(
                    self.eligibility_traces().data(), 2, shape, nb::handle());
              },
              nb::rv_policy::reference_internal);
  bind_common_tabular_agent_methods<phala::agents::WatkinsQLambdaAgent>(
      watkins_lambda_cls);

  // --- M7: Standalone Policies ---

  nb::enum_<phala::policies::PolicyDecayMode>(m, "CppPolicyDecayMode")
      .value("Exponential", phala::policies::PolicyDecayMode::Exponential)
      .value("Linear", phala::policies::PolicyDecayMode::Linear);

  nb::class_<phala::policies::ParameterSchedule>(m, "CppParameterSchedule")
      .def(nb::init<>())
      .def(
          "__init__",
          [](phala::policies::ParameterSchedule *self, phala::Scalar initial,
             phala::Scalar minimum, phala::Scalar decay_rate,
             phala::policies::PolicyDecayMode mode, phala::i64 decay_steps) {
            new (self) phala::policies::ParameterSchedule{
                .initial = initial,
                .minimum = minimum,
                .decay_rate = decay_rate,
                .mode = mode,
                .decay_steps = decay_steps,
            };
          },
          "initial"_a = 1.0, "minimum"_a = 0.05, "decay_rate"_a = 0.995,
          "mode"_a = phala::policies::PolicyDecayMode::Exponential,
          "decay_steps"_a = 1000)
      .def_rw("initial", &phala::policies::ParameterSchedule::initial)
      .def_rw("minimum", &phala::policies::ParameterSchedule::minimum)
      .def_rw("decay_rate", &phala::policies::ParameterSchedule::decay_rate)
      .def_rw("mode", &phala::policies::ParameterSchedule::mode)
      .def_rw("decay_steps", &phala::policies::ParameterSchedule::decay_steps)
      .def("value_at", &phala::policies::ParameterSchedule::value_at,
           "episode"_a);

  nb::class_<phala::policies::Policy>(m, "CppPolicy")
      .def_prop_ro("num_actions", &phala::policies::Policy::num_actions)
      .def_prop_ro("initial_seed", &phala::policies::Policy::initial_seed)
      .def_prop_ro("episode_count", &phala::policies::Policy::episode_count)
      .def_prop_ro("name", &phala::policies::Policy::name)
      .def(
          "select_action",
          [](phala::policies::Policy &self,
             const std::vector<phala::Scalar> &q_values) {
            return self.select_action(q_values);
          },
          "q_values"_a)
      .def(
          "action_probs",
          [](const phala::policies::Policy &self,
             const std::vector<phala::Scalar> &q_values) {
            return self.action_probs(q_values);
          },
          "q_values"_a)
      .def("on_episode_end", &phala::policies::Policy::on_episode_end)
      .def("seed", &phala::policies::Policy::seed, "new_seed"_a)
      .def("reset", &phala::policies::Policy::reset);

  nb::class_<phala::policies::RandomPolicy, phala::policies::Policy>(
      m, "CppRandomPolicy")
      .def(nb::init<phala::i64, phala::Seed>(), "num_actions"_a,
           "seed"_a = phala::random::Rng::default_seed());

  nb::class_<phala::policies::GreedyPolicy, phala::policies::Policy>(
      m, "CppGreedyPolicy")
      .def(nb::init<phala::i64, phala::Seed>(), "num_actions"_a,
           "seed"_a = phala::random::Rng::default_seed());

  nb::class_<phala::policies::EpsilonGreedyPolicy, phala::policies::Policy>(
      m, "CppEpsilonGreedyPolicy")
      .def(nb::init<phala::i64, phala::Scalar, phala::Seed>(), "num_actions"_a,
           "epsilon"_a = 0.1, "seed"_a = phala::random::Rng::default_seed())
      .def(nb::init<phala::i64, phala::policies::ParameterSchedule,
                    phala::Seed>(),
           "num_actions"_a, "schedule"_a,
           "seed"_a = phala::random::Rng::default_seed())
      .def_prop_ro("epsilon", &phala::policies::EpsilonGreedyPolicy::epsilon)
      .def_prop_ro("schedule", &phala::policies::EpsilonGreedyPolicy::schedule);

  nb::class_<phala::policies::SoftmaxPolicy, phala::policies::Policy>(
      m, "CppSoftmaxPolicy")
      .def(nb::init<phala::i64, phala::Scalar, phala::Seed>(), "num_actions"_a,
           "temperature"_a = 1.0, "seed"_a = phala::random::Rng::default_seed())
      .def(nb::init<phala::i64, phala::policies::ParameterSchedule,
                    phala::Seed>(),
           "num_actions"_a, "schedule"_a,
           "seed"_a = phala::random::Rng::default_seed())
      .def_prop_ro("temperature", &phala::policies::SoftmaxPolicy::temperature)
      .def_prop_ro("schedule", &phala::policies::SoftmaxPolicy::schedule);

  // --- M10: Continuous Control Environments & Linear Function Approximation
  // ---

  nb::class_<phala::env::ContinuousOutcome>(m, "ContinuousOutcome")
      .def(nb::init<>())
      .def_rw("next_observation",
              &phala::env::ContinuousOutcome::next_observation)
      .def_rw("reward", &phala::env::ContinuousOutcome::reward)
      .def_rw("flags", &phala::env::ContinuousOutcome::flags)
      .def_prop_ro("done", &phala::env::ContinuousOutcome::done);

  nb::class_<phala::env::CartPole>(m, "CppCartPole")
      .def(nb::init<phala::i64, phala::Seed>(), "max_steps"_a = 500,
           "seed"_a = phala::random::Rng::default_seed())
      .def("seed", &phala::env::CartPole::seed, "new_seed"_a)
      .def("reset",
           [](phala::env::CartPole &self) {
             const auto s = self.reset();
             return std::vector<phala::Scalar>(s.begin(), s.end());
           })
      .def("step", &phala::env::CartPole::step, "action"_a)
      .def_prop_ro("state_dim", &phala::env::CartPole::state_dim)
      .def_prop_ro("num_actions", &phala::env::CartPole::num_actions)
      .def_prop_ro("max_steps", &phala::env::CartPole::max_steps)
      .def_prop_ro("elapsed_steps", &phala::env::CartPole::elapsed_steps)
      .def_prop_ro("current_observation",
                   [](const phala::env::CartPole &self) {
                     const auto s = self.current_observation();
                     return std::vector<phala::Scalar>(s.begin(), s.end());
                   })
      .def_prop_ro("low", &phala::env::CartPole::low)
      .def_prop_ro("high", &phala::env::CartPole::high);

  nb::class_<phala::env::MountainCar>(m, "CppMountainCar")
      .def(nb::init<phala::i64, phala::Seed>(), "max_steps"_a = 200,
           "seed"_a = phala::random::Rng::default_seed())
      .def("seed", &phala::env::MountainCar::seed, "new_seed"_a)
      .def("reset",
           [](phala::env::MountainCar &self) {
             const auto s = self.reset();
             return std::vector<phala::Scalar>(s.begin(), s.end());
           })
      .def("step", &phala::env::MountainCar::step, "action"_a)
      .def_prop_ro("state_dim", &phala::env::MountainCar::state_dim)
      .def_prop_ro("num_actions", &phala::env::MountainCar::num_actions)
      .def_prop_ro("max_steps", &phala::env::MountainCar::max_steps)
      .def_prop_ro("elapsed_steps", &phala::env::MountainCar::elapsed_steps)
      .def_prop_ro("current_observation",
                   [](const phala::env::MountainCar &self) {
                     const auto s = self.current_observation();
                     return std::vector<phala::Scalar>(s.begin(), s.end());
                   })
      .def_prop_ro("low", &phala::env::MountainCar::low)
      .def_prop_ro("high", &phala::env::MountainCar::high);

  nb::class_<phala::features::FeatureExtractor>(m, "CppFeatureExtractor")
      .def_prop_ro("state_dim", &phala::features::FeatureExtractor::state_dim)
      .def_prop_ro("num_features",
                   &phala::features::FeatureExtractor::num_features)
      .def_prop_ro("is_sparse", &phala::features::FeatureExtractor::is_sparse)
      .def_prop_ro("name", &phala::features::FeatureExtractor::name)
      .def(
          "transform",
          [](const phala::features::FeatureExtractor &self,
             const std::vector<phala::Scalar> &state) {
            return self.transform(state);
          },
          "state"_a);

  nb::class_<phala::features::TileCoding, phala::features::FeatureExtractor>(
      m, "CppTileCoding")
      .def(nb::init<std::vector<phala::Scalar>, std::vector<phala::Scalar>,
                    std::vector<phala::i64>, phala::i64>(),
           "low"_a, "high"_a, "tiles_per_dim"_a, "num_tilings"_a = 8)
      .def_prop_ro("num_tilings", &phala::features::TileCoding::num_tilings)
      .def_prop_ro("tiles_per_dim", &phala::features::TileCoding::tiles_per_dim)
      .def(
          "active_tiles",
          [](const phala::features::TileCoding &self,
             const std::vector<phala::Scalar> &state) {
            std::vector<phala::usize> indices;
            self.active_tiles(state, indices);
            return indices;
          },
          "state"_a);

  nb::class_<phala::features::RBFFeatures, phala::features::FeatureExtractor>(
      m, "CppRBFFeatures")
      .def(nb::init<std::vector<phala::Scalar>, std::vector<phala::Scalar>,
                    std::vector<phala::i64>, phala::Scalar, bool>(),
           "low"_a, "high"_a, "centers_per_dim"_a, "sigma"_a = 0.25,
           "include_bias"_a = true)
      .def_prop_ro("sigma", &phala::features::RBFFeatures::sigma)
      .def_prop_ro("include_bias", &phala::features::RBFFeatures::include_bias)
      .def_prop_ro("num_centers", &phala::features::RBFFeatures::num_centers);

  nb::class_<phala::agents::LinearActionExplanation>(
      m, "CppLinearActionExplanation")
      .def_ro("action", &phala::agents::LinearActionExplanation::action)
      .def_ro("q_value", &phala::agents::LinearActionExplanation::q_value)
      .def_ro("advantage", &phala::agents::LinearActionExplanation::advantage)
      .def_ro("policy_prob",
              &phala::agents::LinearActionExplanation::policy_prob)
      .def_ro("is_greedy", &phala::agents::LinearActionExplanation::is_greedy);

  nb::class_<phala::agents::LinearStateExplanation>(m,
                                                    "CppLinearStateExplanation")
      .def_ro("state", &phala::agents::LinearStateExplanation::state)
      .def_ro("state_value",
              &phala::agents::LinearStateExplanation::state_value)
      .def_ro("greedy_action",
              &phala::agents::LinearStateExplanation::greedy_action)
      .def_ro("policy_entropy",
              &phala::agents::LinearStateExplanation::policy_entropy)
      .def_ro("feature_l2_norm",
              &phala::agents::LinearStateExplanation::feature_l2_norm)
      .def_ro("active_feature_count",
              &phala::agents::LinearStateExplanation::active_feature_count)
      .def_ro("actions", &phala::agents::LinearStateExplanation::actions)
      .def_ro("summary", &phala::agents::LinearStateExplanation::summary);

  nb::class_<phala::agents::SemiGradientSarsaLambdaAgent>(
      m, "CppSemiGradientSarsaLambdaAgent")
      .def(nb::init<std::shared_ptr<phala::features::FeatureExtractor>,
                    phala::i64, phala::Scalar, phala::Scalar, phala::Scalar,
                    phala::agents::TraceMode, phala::agents::EpsilonSchedule,
                    phala::Seed, std::shared_ptr<phala::policies::Policy>>(),
           "extractor"_a, "num_actions"_a, "learning_rate"_a = 0.05,
           "discount_factor"_a = 0.99, "lambda"_a = 0.8,
           "trace_mode"_a = phala::agents::TraceMode::Replacing,
           "schedule"_a = phala::agents::EpsilonSchedule{},
           "seed"_a = phala::random::Rng::default_seed(), "policy"_a = nullptr)
      .def("seed", &phala::agents::SemiGradientSarsaLambdaAgent::seed,
           "new_seed"_a)
      .def("reset_parameters",
           &phala::agents::SemiGradientSarsaLambdaAgent::reset_parameters)
      .def("reset_traces",
           &phala::agents::SemiGradientSarsaLambdaAgent::reset_traces)
      .def_prop_ro("state_dim",
                   &phala::agents::SemiGradientSarsaLambdaAgent::state_dim)
      .def_prop_ro("num_features",
                   &phala::agents::SemiGradientSarsaLambdaAgent::num_features)
      .def_prop_ro("num_actions",
                   &phala::agents::SemiGradientSarsaLambdaAgent::num_actions)
      .def_prop_ro("learning_rate",
                   &phala::agents::SemiGradientSarsaLambdaAgent::learning_rate)
      .def_prop_ro(
          "discount_factor",
          &phala::agents::SemiGradientSarsaLambdaAgent::discount_factor)
      .def_prop_ro("lambda_",
                   &phala::agents::SemiGradientSarsaLambdaAgent::lambda)
      .def_prop_ro("trace_mode",
                   &phala::agents::SemiGradientSarsaLambdaAgent::trace_mode)
      .def_prop_ro(
          "current_epsilon",
          &phala::agents::SemiGradientSarsaLambdaAgent::current_epsilon)
      .def_prop_ro("history",
                   &phala::agents::SemiGradientSarsaLambdaAgent::history)
      .def(
          "q_values",
          [](const phala::agents::SemiGradientSarsaLambdaAgent &self,
             const std::vector<phala::Scalar> &state) {
            return self.q_values(state);
          },
          "state"_a)
      .def(
          "predict",
          [](phala::agents::SemiGradientSarsaLambdaAgent &self,
             const std::vector<phala::Scalar> &state,
             bool deterministic) { return self.predict(state, deterministic); },
          "state"_a, "deterministic"_a = true)
      .def(
          "update_step",
          [](phala::agents::SemiGradientSarsaLambdaAgent &self,
             const std::vector<phala::Scalar> &state, phala::ActionId action,
             phala::Scalar reward, const std::vector<phala::Scalar> &next_state,
             phala::ActionId next_action, phala::StepFlags flags) {
            return self.update_step(state, action, reward, next_state,
                                    next_action, flags);
          },
          "state"_a, "action"_a, "reward"_a, "next_state"_a, "next_action"_a,
          "flags"_a)
      .def(
          "fit_cart_pole",
          [](phala::agents::SemiGradientSarsaLambdaAgent &self,
             phala::env::CartPole &env, phala::i64 episodes,
             phala::i64 max_steps) { self.fit(env, episodes, max_steps); },
          "env"_a, "episodes"_a, "max_steps_per_episode"_a = 500)
      .def(
          "fit_mountain_car",
          [](phala::agents::SemiGradientSarsaLambdaAgent &self,
             phala::env::MountainCar &env, phala::i64 episodes,
             phala::i64 max_steps) { self.fit(env, episodes, max_steps); },
          "env"_a, "episodes"_a, "max_steps_per_episode"_a = 200)
      .def(
          "explain_state",
          [](const phala::agents::SemiGradientSarsaLambdaAgent &self,
             const std::vector<phala::Scalar> &state) {
            return self.explain_state(state);
          },
          "state"_a)
      .def(
          "weights_view",
          [](phala::agents::SemiGradientSarsaLambdaAgent &self) {
            const phala::usize a =
                static_cast<phala::usize>(self.num_actions());
            const phala::usize d =
                static_cast<phala::usize>(self.num_features());
            phala::usize shape[2] = {a, d};
            return nb::ndarray<nb::numpy, const phala::Scalar, nb::ndim<2>>(
                self.weights().data(), 2, shape, nb::handle());
          },
          nb::rv_policy::reference_internal)
      .def(
          "eligibility_traces_view",
          [](phala::agents::SemiGradientSarsaLambdaAgent &self) {
            const phala::usize a =
                static_cast<phala::usize>(self.num_actions());
            const phala::usize d =
                static_cast<phala::usize>(self.num_features());
            phala::usize shape[2] = {a, d};
            return nb::ndarray<nb::numpy, const phala::Scalar, nb::ndim<2>>(
                self.eligibility_traces().data(), 2, shape, nb::handle());
          },
          nb::rv_policy::reference_internal);

  // --- M22: C++20 Tensor & Reverse-Mode Autograd ---
  bind_nn(m);
  bind_replay(m);
}
