// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 V SS Karthik

#pragma once

#include <cstddef>
#include <cstdint>

namespace phala::core {
// Using concise fixed-width primitive aliases
using u8 = std::uint8_t;
using u16 = std::uint16_t;
using u32 = std::uint32_t;
using u64 = std::uint64_t;
using i32 = std::int32_t;
using i64 = std::int64_t;
using f32 = float;
using f64 = double;
using usize = std::size_t;

// Domain specific RL types
using Scalar = f64;
using StateId = i64;
using ActionId = i64;
using Seed = u64;

inline constexpr StateId kInvalidState = -1;
inline constexpr ActionId kInvalidAction = -1;

struct StepFlags {
  bool terminated{false};
  bool truncated{false};

  [[nodiscard]] constexpr bool done() const noexcept {
    return terminated || truncated;
  }

  constexpr bool operator==(const StepFlags &) const noexcept = default;
};

struct DiscreteTransition {
  StateId state{kInvalidState};
  ActionId action{kInvalidAction};
  Scalar reward{0.0};
  StateId next_state{kInvalidState};
  StepFlags flags{};

  [[nodiscard]] constexpr bool done() const noexcept { return flags.done(); }

  constexpr bool
  operator==(const DiscreteTransition &) const noexcept = default;
};

} // namespace phala::core

namespace phala {
using core::ActionId;
using core::DiscreteTransition;
using core::f32;
using core::f64;
using core::i32;
using core::i64;
using core::Scalar;
using core::Seed;
using core::StateId;
using core::StepFlags;
using core::u16;
using core::u32;
using core::u64;
using core::u8;
using core::usize;
} // namespace phala
