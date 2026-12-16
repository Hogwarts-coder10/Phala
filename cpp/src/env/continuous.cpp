// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 V SS Karthik

#include "phala/env/continuous.hpp"

#include <algorithm>
#include <cmath>
#include <numbers>
#include <stdexcept>

namespace phala::env {

// -----------------------------------------------------------------------------
// CartPole
// -----------------------------------------------------------------------------
CartPole::CartPole(i64 max_steps, Seed seed)
    : max_steps_(max_steps), rng_(seed), state_(4, 0.0) {
  if (max_steps_ <= 0) {
    throw std::invalid_argument("CartPole max_steps must be > 0");
  }
  reset();
}

void CartPole::seed(Seed new_seed) { rng_.seed(new_seed); }

std::span<const Scalar> CartPole::reset() {
  for (usize i = 0; i < 4; ++i) {
    state_[i] = rng_.uniform_real(-0.05, 0.05);
  }
  steps_ = 0;
  terminated_ = false;
  return state_;
}

ContinuousOutcome CartPole::step(ActionId action) {
  if (action < 0 || action >= 2) {
    throw std::out_of_range("CartPole action must be 0 or 1");
  }
  if (terminated_) {
    throw std::logic_error(
        "Cannot call step() after CartPole terminated; call reset()");
  }

  constexpr Scalar gravity = 9.8;
  constexpr Scalar mass_cart = 1.0;
  constexpr Scalar mass_pole = 0.1;
  constexpr Scalar total_mass = mass_cart + mass_pole;
  constexpr Scalar length = 0.5; // half-pole length
  constexpr Scalar polemass_length = mass_pole * length;
  constexpr Scalar force_mag = 10.0;
  constexpr Scalar tau = 0.02;
  constexpr Scalar theta_threshold_rad =
      12.0 * std::numbers::pi_v<Scalar> / 180.0;
  constexpr Scalar x_threshold = 2.4;

  Scalar x = state_[0];
  Scalar x_dot = state_[1];
  Scalar theta = state_[2];
  Scalar theta_dot = state_[3];

  const Scalar force = (action == 1) ? force_mag : -force_mag;
  const Scalar cos_theta = std::cos(theta);
  const Scalar sin_theta = std::sin(theta);

  const Scalar temp =
      (force + polemass_length * theta_dot * theta_dot * sin_theta) /
      total_mass;
  const Scalar theta_acc =
      (gravity * sin_theta - cos_theta * temp) /
      (length * (4.0 / 3.0 - mass_pole * cos_theta * cos_theta / total_mass));
  const Scalar x_acc =
      temp - polemass_length * theta_acc * cos_theta / total_mass;

  // Semi-implicit Euler matching standard Gym/Gymnasium CartPole-v1
  x += tau * x_dot;
  x_dot += tau * x_acc;
  theta += tau * theta_dot;
  theta_dot += tau * theta_acc;

  state_[0] = x;
  state_[1] = x_dot;
  state_[2] = theta;
  state_[3] = theta_dot;
  ++steps_;

  const bool out_of_bounds =
      (x < -x_threshold || x > x_threshold || theta < -theta_threshold_rad ||
       theta > theta_threshold_rad);
  terminated_ = out_of_bounds;
  const bool truncated = (!terminated_ && steps_ >= max_steps_);

  StepFlags flags{};
  flags.terminated = terminated_;
  flags.truncated = truncated;

  return ContinuousOutcome{
      .next_observation = state_,
      .reward = 1.0,
      .flags = flags,
  };
}

std::vector<Scalar> CartPole::low() const {
  constexpr Scalar theta_lim = 24.0 * std::numbers::pi_v<Scalar> / 180.0;
  return {-4.8, -5.0, -theta_lim, -5.0};
}

std::vector<Scalar> CartPole::high() const {
  constexpr Scalar theta_lim = 24.0 * std::numbers::pi_v<Scalar> / 180.0;
  return {4.8, 5.0, theta_lim, 5.0};
}

// -----------------------------------------------------------------------------
// MountainCar
// -----------------------------------------------------------------------------
MountainCar::MountainCar(i64 max_steps, Seed seed)
    : max_steps_(max_steps), rng_(seed), state_(2, 0.0) {
  if (max_steps_ <= 0) {
    throw std::invalid_argument("MountainCar max_steps must be > 0");
  }
  reset();
}

void MountainCar::seed(Seed new_seed) { rng_.seed(new_seed); }

std::span<const Scalar> MountainCar::reset() {
  state_[0] = rng_.uniform_real(-0.6, -0.4);
  state_[1] = 0.0;
  steps_ = 0;
  terminated_ = false;
  return state_;
}

ContinuousOutcome MountainCar::step(ActionId action) {
  if (action < 0 || action >= 3) {
    throw std::out_of_range("MountainCar action must be 0, 1, or 2");
  }
  if (terminated_) {
    throw std::logic_error(
        "Cannot call step() after MountainCar terminated; call reset()");
  }

  constexpr Scalar min_pos = -1.2;
  constexpr Scalar max_pos = 0.6;
  constexpr Scalar max_speed = 0.07;
  constexpr Scalar goal_pos = 0.5;
  constexpr Scalar force = 0.001;
  constexpr Scalar gravity = 0.0025;

  Scalar position = state_[0];
  Scalar velocity = state_[1];

  velocity += static_cast<Scalar>(action - 1) * force -
              std::cos(3.0 * position) * gravity;
  velocity = std::clamp(velocity, -max_speed, max_speed);
  position += velocity;
  position = std::clamp(position, min_pos, max_pos);

  if (position <= min_pos && velocity < 0.0) {
    velocity = 0.0;
  }

  state_[0] = position;
  state_[1] = velocity;
  ++steps_;

  terminated_ = (position >= goal_pos);
  const bool truncated = (!terminated_ && steps_ >= max_steps_);

  StepFlags flags{};
  flags.terminated = terminated_;
  flags.truncated = truncated;

  return ContinuousOutcome{
      .next_observation = state_,
      .reward = -1.0,
      .flags = flags,
  };
}

std::vector<Scalar> MountainCar::low() const { return {-1.2, -0.07}; }
std::vector<Scalar> MountainCar::high() const { return {0.6, 0.07}; }

} // namespace phala::env
