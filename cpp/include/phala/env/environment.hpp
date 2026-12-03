// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 V SS Karthik

#pragma once

#include "phala/core/types.hpp"
#include "phala/env/space.hpp"

namespace phala::env {

struct DiscreteOutcome {
  StateId next_state{core::kInvalidState};
  Scalar reward{0.0};
  StepFlags flags{};

  [[nodiscard]] constexpr bool done() const noexcept { return flags.done(); }

  constexpr bool operator==(const DiscreteOutcome &) const noexcept = default;
};

class DiscreteEnvironment {
public:
  virtual ~DiscreteEnvironment() = default;

  virtual void seed(Seed new_seed) = 0;
  virtual StateId reset() = 0;
  virtual DiscreteOutcome step(ActionId action) = 0;

  [[nodiscard]] virtual i64 num_states() const noexcept = 0;
  [[nodiscard]] virtual i64 num_actions() const noexcept = 0;
  [[nodiscard]] virtual StateId current_state() const noexcept = 0;

  [[nodiscard]] DiscreteSpace observation_space() const {
    return DiscreteSpace(num_states());
  }

  [[nodiscard]] DiscreteSpace action_space() const {
    return DiscreteSpace(num_actions());
  }
};

} // namespace phala::env
