// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 V SS Karthik

#pragma once

#include <string>
#include <utility>
#include <vector>

#include "phala/core/types.hpp"
#include "phala/env/environment.hpp"
#include "phala/env/tabular_mdp.hpp"
#include "phala/random/rng.hpp"

namespace phala::env {

// Actions for 2D grid environments: 0=Up, 1=Right, 2=Down, 3=Left
enum class GridAction : ActionId {
  Up = 0,
  Right = 1,
  Down = 2,
  Left = 3,
};

// 1. Stationary K-Armed Bandit
class MultiArmedBandit final : public DiscreteEnvironment {
public:
  explicit MultiArmedBandit(std::vector<Scalar> arm_means,
                            Scalar reward_stddev = 1.0,
                            Seed seed = random::Rng::default_seed());

  void seed(Seed new_seed) override;
  StateId reset() override;
  DiscreteOutcome step(ActionId action) override;

  [[nodiscard]] i64 num_states() const noexcept override { return 1; }
  [[nodiscard]] i64 num_actions() const noexcept override {
    return static_cast<i64>(means_.size());
  }
  [[nodiscard]] StateId current_state() const noexcept override { return 0; }

  [[nodiscard]] const std::vector<Scalar> &arm_means() const noexcept {
    return means_;
  }
  [[nodiscard]] Scalar reward_stddev() const noexcept { return stddev_; }
  [[nodiscard]] ActionId optimal_action() const noexcept {
    return optimal_action_;
  }
  [[nodiscard]] Scalar optimal_value() const noexcept {
    return means_[static_cast<usize>(optimal_action_)];
  }

private:
  std::vector<Scalar> means_;
  Scalar stddev_;
  random::Rng rng_;
  ActionId optimal_action_{0};
};

// 2. Configurable 2D GridWorld
class GridWorld final : public DiscreteEnvironment {
public:
  GridWorld(i64 rows = 4, i64 cols = 4, std::pair<i64, i64> start = {0, 0},
            std::pair<i64, i64> goal = {3, 3},
            std::vector<std::pair<i64, i64>> obstacles = {},
            std::vector<std::pair<i64, i64>> pits = {},
            Scalar step_reward = -0.04, Scalar goal_reward = 1.0,
            Scalar pit_reward = -1.0, Scalar slip_prob = 0.0,
            i64 max_steps = 200, Seed seed = random::Rng::default_seed());

  void seed(Seed new_seed) override { env_.seed(new_seed); }
  StateId reset() override { return env_.reset(); }
  DiscreteOutcome step(ActionId action) override { return env_.step(action); }

  [[nodiscard]] i64 num_states() const noexcept override {
    return env_.num_states();
  }
  [[nodiscard]] i64 num_actions() const noexcept override { return 4; }
  [[nodiscard]] StateId current_state() const noexcept override {
    return env_.current_state();
  }

  [[nodiscard]] i64 rows() const noexcept { return rows_; }
  [[nodiscard]] i64 cols() const noexcept { return cols_; }
  [[nodiscard]] StateId coord_to_state(i64 row, i64 col) const;
  [[nodiscard]] std::pair<i64, i64> state_to_coord(StateId state) const;
  [[nodiscard]] const TabularMDP &mdp() const noexcept { return env_.mdp(); }

private:
  static TabularMDP build_mdp(i64 rows, i64 cols, std::pair<i64, i64> start,
                              std::pair<i64, i64> goal,
                              const std::vector<std::pair<i64, i64>> &obstacles,
                              const std::vector<std::pair<i64, i64>> &pits,
                              Scalar step_reward, Scalar goal_reward,
                              Scalar pit_reward, Scalar slip_prob);

  i64 rows_;
  i64 cols_;
  MdpEnvironment env_;
};

// 3. FrozenLake (4x4 and 8x8 standard layouts or custom ASCII map)
class FrozenLake final : public DiscreteEnvironment {
public:
  explicit FrozenLake(bool is_slippery = true, i64 map_size = 4,
                      i64 max_steps = 100,
                      Seed seed = random::Rng::default_seed());

  void seed(Seed new_seed) override { env_.seed(new_seed); }
  StateId reset() override { return env_.reset(); }
  DiscreteOutcome step(ActionId action) override { return env_.step(action); }

  [[nodiscard]] i64 num_states() const noexcept override {
    return env_.num_states();
  }
  [[nodiscard]] i64 num_actions() const noexcept override { return 4; }
  [[nodiscard]] StateId current_state() const noexcept override {
    return env_.current_state();
  }

  [[nodiscard]] i64 rows() const noexcept { return rows_; }
  [[nodiscard]] i64 cols() const noexcept { return cols_; }
  [[nodiscard]] bool is_slippery() const noexcept { return is_slippery_; }
  [[nodiscard]] const TabularMDP &mdp() const noexcept { return env_.mdp(); }

private:
  static TabularMDP build_mdp(bool is_slippery, i64 map_size, i64 &out_rows,
                              i64 &out_cols);

  bool is_slippery_;
  i64 rows_{4};
  i64 cols_{4};
  MdpEnvironment env_;
};

// 4. CliffWalking (4x12 Sutton & Barto classic)
class CliffWalking final : public DiscreteEnvironment {
public:
  explicit CliffWalking(i64 max_steps = 500,
                        Seed seed = random::Rng::default_seed());

  void seed(Seed new_seed) override { env_.seed(new_seed); }
  StateId reset() override { return env_.reset(); }
  DiscreteOutcome step(ActionId action) override { return env_.step(action); }

  [[nodiscard]] i64 num_states() const noexcept override { return 48; }
  [[nodiscard]] i64 num_actions() const noexcept override { return 4; }
  [[nodiscard]] StateId current_state() const noexcept override {
    return env_.current_state();
  }

  [[nodiscard]] i64 rows() const noexcept { return 4; }
  [[nodiscard]] i64 cols() const noexcept { return 12; }
  [[nodiscard]] const TabularMDP &mdp() const noexcept { return env_.mdp(); }

private:
  static TabularMDP build_mdp();

  MdpEnvironment env_;
};

} // namespace phala::env
