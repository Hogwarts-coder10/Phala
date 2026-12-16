// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 V SS Karthik

#pragma once

#include <span>
#include <vector>

#include "phala/core/types.hpp"
#include "phala/env/space.hpp"
#include "phala/random/rng.hpp"

namespace phala::env {

struct ContinuousOutcome {
  std::vector<Scalar> next_observation{};
  Scalar reward{0.0};
  StepFlags flags{};

  [[nodiscard]] constexpr bool done() const noexcept { return flags.done(); }
};

class ContinuousEnvironment {
public:
  virtual ~ContinuousEnvironment() = default;

  virtual void seed(Seed new_seed) = 0;
  virtual std::span<const Scalar> reset() = 0;
  virtual ContinuousOutcome step(ActionId action) = 0;

  [[nodiscard]] virtual i64 state_dim() const noexcept = 0;
  [[nodiscard]] virtual i64 num_actions() const noexcept = 0;
  [[nodiscard]] virtual std::span<const Scalar>
  current_observation() const noexcept = 0;
  [[nodiscard]] virtual std::vector<Scalar> low() const = 0;
  [[nodiscard]] virtual std::vector<Scalar> high() const = 0;

  [[nodiscard]] DiscreteSpace action_space() const {
    return DiscreteSpace(num_actions());
  }
};

// 1. CartPole-v1 (Barto, Sutton & Anderson 1983)
// Observation: [x, x_dot, theta, theta_dot], Actions: {0: Left, 1: Right}
class CartPole final : public ContinuousEnvironment {
public:
  explicit CartPole(i64 max_steps = 500,
                    Seed seed = random::Rng::default_seed());

  void seed(Seed new_seed) override;
  std::span<const Scalar> reset() override;
  ContinuousOutcome step(ActionId action) override;

  [[nodiscard]] i64 state_dim() const noexcept override { return 4; }
  [[nodiscard]] i64 num_actions() const noexcept override { return 2; }
  [[nodiscard]] std::span<const Scalar>
  current_observation() const noexcept override {
    return state_;
  }
  [[nodiscard]] std::vector<Scalar> low() const override;
  [[nodiscard]] std::vector<Scalar> high() const override;
  [[nodiscard]] i64 max_steps() const noexcept { return max_steps_; }
  [[nodiscard]] i64 elapsed_steps() const noexcept { return steps_; }

private:
  i64 max_steps_;
  i64 steps_{0};
  bool terminated_{false};
  random::Rng rng_;
  std::vector<Scalar> state_;
};

// 2. MountainCar-v0 (Moore 1990)
// Observation: [position, velocity], Actions: {0: Push Left, 1: Coast, 2: Push
// Right}
class MountainCar final : public ContinuousEnvironment {
public:
  explicit MountainCar(i64 max_steps = 200,
                       Seed seed = random::Rng::default_seed());

  void seed(Seed new_seed) override;
  std::span<const Scalar> reset() override;
  ContinuousOutcome step(ActionId action) override;

  [[nodiscard]] i64 state_dim() const noexcept override { return 2; }
  [[nodiscard]] i64 num_actions() const noexcept override { return 3; }
  [[nodiscard]] std::span<const Scalar>
  current_observation() const noexcept override {
    return state_;
  }
  [[nodiscard]] std::vector<Scalar> low() const override;
  [[nodiscard]] std::vector<Scalar> high() const override;
  [[nodiscard]] i64 max_steps() const noexcept { return max_steps_; }
  [[nodiscard]] i64 elapsed_steps() const noexcept { return steps_; }

private:
  i64 max_steps_;
  i64 steps_{0};
  bool terminated_{false};
  random::Rng rng_;
  std::vector<Scalar> state_;
};

} // namespace phala::env
