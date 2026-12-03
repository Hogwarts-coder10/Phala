// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 V SS Karthik

#include <nanobind/nanobind.h>
#include <nanobind/ndarray.h>
#include <nanobind/stl/pair.h>
#include <nanobind/stl/string.h>
#include <nanobind/stl/string_view.h>
#include <nanobind/stl/vector.h>

#include <sstream>
#include <vector>

#include "phala/core/types.hpp"
#include "phala/core/version.hpp"
#include "phala/env/classic.hpp"
#include "phala/env/environment.hpp"
#include "phala/env/space.hpp"
#include "phala/env/tabular_mdp.hpp"
#include "phala/random/rng.hpp"

namespace nb = nanobind;
using namespace nb::literals;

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
}
