// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 V SS Karthik

#include <nanobind/nanobind.h>
#include <nanobind/ndarray.h>
#include <nanobind/stl/vector.h>

#include <cstddef>

#include "phala/replay/buffer.hpp"
#include "phala/replay/prioritized.hpp"

namespace nb = nanobind;
using namespace nb::literals;
using namespace phala::replay;

void bind_replay(nb::module_ &m) {
  auto replay_mod =
      m.def_submodule("replay", "C++20 experience replay buffers.");

  nb::class_<TransitionBatch>(replay_mod, "TransitionBatch")
      .def_ro("batch_size", &TransitionBatch::batch_size)
      .def_ro("state_dim", &TransitionBatch::state_dim)
      .def_prop_ro(
          "states",
          [](const TransitionBatch &b) {
            std::size_t shape[2] = {b.batch_size, b.state_dim};
            return nb::ndarray<nb::numpy, const phala::Scalar, nb::ndim<2>>(
                b.states.data(), 2, shape, nb::handle());
          },
          nb::rv_policy::reference_internal)
      .def_prop_ro(
          "next_states",
          [](const TransitionBatch &b) {
            std::size_t shape[2] = {b.batch_size, b.state_dim};
            return nb::ndarray<nb::numpy, const phala::Scalar, nb::ndim<2>>(
                b.next_states.data(), 2, shape, nb::handle());
          },
          nb::rv_policy::reference_internal)
      .def_prop_ro(
          "actions",
          [](const TransitionBatch &b) {
            std::size_t shape[1] = {b.batch_size};
            return nb::ndarray<nb::numpy, const phala::i64, nb::ndim<1>>(
                b.actions.data(), 1, shape, nb::handle());
          },
          nb::rv_policy::reference_internal)
      .def_prop_ro(
          "rewards",
          [](const TransitionBatch &b) {
            std::size_t shape[1] = {b.batch_size};
            return nb::ndarray<nb::numpy, const phala::Scalar, nb::ndim<1>>(
                b.rewards.data(), 1, shape, nb::handle());
          },
          nb::rv_policy::reference_internal)
      .def_prop_ro(
          "terminated",
          [](const TransitionBatch &b) {
            std::size_t shape[1] = {b.batch_size};
            return nb::ndarray<nb::numpy, const phala::u8, nb::ndim<1>>(
                b.terminated.data(), 1, shape, nb::handle());
          },
          nb::rv_policy::reference_internal)
      .def_prop_ro(
          "truncated",
          [](const TransitionBatch &b) {
            std::size_t shape[1] = {b.batch_size};
            return nb::ndarray<nb::numpy, const phala::u8, nb::ndim<1>>(
                b.truncated.data(), 1, shape, nb::handle());
          },
          nb::rv_policy::reference_internal);

  nb::class_<PrioritizedBatch>(replay_mod, "PrioritizedBatch")
      .def_ro("transitions", &PrioritizedBatch::transitions)
      .def_prop_ro(
          "indices",
          [](const PrioritizedBatch &b) {
            std::size_t shape[1] = {b.indices.size()};
            return nb::ndarray<nb::numpy, const std::size_t, nb::ndim<1>>(
                b.indices.data(), 1, shape, nb::handle());
          },
          nb::rv_policy::reference_internal)
      .def_prop_ro(
          "weights",
          [](const PrioritizedBatch &b) {
            std::size_t shape[1] = {b.weights.size()};
            return nb::ndarray<nb::numpy, const phala::Scalar, nb::ndim<1>>(
                b.weights.data(), 1, shape, nb::handle());
          },
          nb::rv_policy::reference_internal);

  nb::class_<ReplayBuffer>(replay_mod, "ReplayBuffer")
      .def(nb::init<std::size_t, std::size_t, phala::Seed>(), "capacity"_a,
           "state_dim"_a, "seed"_a = phala::random::Rng::default_seed())
      .def("push",
           nb::overload_cast<const std::vector<phala::Scalar> &, phala::i64,
                             phala::Scalar, const std::vector<phala::Scalar> &,
                             bool, bool>(&ReplayBuffer::push),
           "state"_a, "action"_a, "reward"_a, "next_state"_a, "terminated"_a,
           "truncated"_a)
      .def("sample", &ReplayBuffer::sample, "batch_size"_a)
      .def("clear", &ReplayBuffer::clear)
      .def("seed", &ReplayBuffer::seed, "new_seed"_a)
      .def_prop_ro("capacity", &ReplayBuffer::capacity)
      .def_prop_ro("state_dim", &ReplayBuffer::state_dim)
      .def_prop_ro("size", &ReplayBuffer::size)
      .def_prop_ro("cursor", &ReplayBuffer::cursor)
      .def_prop_ro("empty", &ReplayBuffer::empty)
      .def_prop_ro("full", &ReplayBuffer::full)
      .def("__len__", &ReplayBuffer::size);

  nb::class_<PrioritizedReplayBuffer>(replay_mod, "PrioritizedReplayBuffer")
      .def(nb::init<std::size_t, std::size_t, phala::Scalar, phala::Scalar,
                    phala::Scalar, phala::Seed>(),
           "capacity"_a, "state_dim"_a, "alpha"_a = 0.6, "beta"_a = 0.4,
           "eps"_a = 1e-6, "seed"_a = phala::random::Rng::default_seed())
      .def("push",
           nb::overload_cast<const std::vector<phala::Scalar> &, phala::i64,
                             phala::Scalar, const std::vector<phala::Scalar> &,
                             bool, bool>(&PrioritizedReplayBuffer::push),
           "state"_a, "action"_a, "reward"_a, "next_state"_a, "terminated"_a,
           "truncated"_a)
      .def("sample", &PrioritizedReplayBuffer::sample, "batch_size"_a)
      .def("update_priorities", &PrioritizedReplayBuffer::update_priorities,
           "indices"_a, "td_errors"_a)
      .def("set_beta", &PrioritizedReplayBuffer::set_beta, "beta"_a)
      .def("clear", &PrioritizedReplayBuffer::clear)
      .def("seed", &PrioritizedReplayBuffer::seed, "new_seed"_a)
      .def_prop_ro("capacity", &PrioritizedReplayBuffer::capacity)
      .def_prop_ro("state_dim", &PrioritizedReplayBuffer::state_dim)
      .def_prop_ro("size", &PrioritizedReplayBuffer::size)
      .def_prop_ro("empty", &PrioritizedReplayBuffer::empty)
      .def_prop_ro("full", &PrioritizedReplayBuffer::full)
      .def_prop_ro("alpha", &PrioritizedReplayBuffer::alpha)
      .def_prop_ro("beta", &PrioritizedReplayBuffer::beta)
      .def_prop_ro("eps", &PrioritizedReplayBuffer::eps)
      .def_prop_ro("max_priority", &PrioritizedReplayBuffer::max_priority)
      .def_prop_ro("total_priority", &PrioritizedReplayBuffer::total_priority)
      .def("__len__", &PrioritizedReplayBuffer::size);
}
