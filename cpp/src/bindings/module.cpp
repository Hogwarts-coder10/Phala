// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 V SS Karthik

#include <nanobind/nanobind.h>
#include <nanobind/stl/string.h>
#include <nanobind/stl/string_view.h>
#include <nanobind/stl/vector.h>

#include <sstream>
#include <vector>

#include "phala/core/types.hpp"
#include "phala/core/version.hpp"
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
}
