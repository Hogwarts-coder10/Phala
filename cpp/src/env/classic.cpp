// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 V SS Karthik

#include "phala/env/classic.hpp"

#include <algorithm>
#include <array>
#include <set>
#include <stdexcept>

#include "phala/core/validation.hpp"

namespace phala::env {

namespace {

std::pair<i64, i64> step_grid_coord(i64 r, i64 c, ActionId action, i64 rows,
                                    i64 cols) {
  i64 nr = r;
  i64 nc = c;
  switch (action) {
  case 0: // Up
    nr = std::max<i64>(0, r - 1);
    break;
  case 1: // Right
    nc = std::min<i64>(cols - 1, c + 1);
    break;
  case 2: // Down
    nr = std::min<i64>(rows - 1, r + 1);
    break;
  case 3: // Left
    nc = std::max<i64>(0, c - 1);
    break;
  default:
    throw std::out_of_range("Grid action must be in [0, 3]");
  }
  return {nr, nc};
}

} // namespace

// --- 1. MultiArmedBandit ---

MultiArmedBandit::MultiArmedBandit(std::vector<Scalar> arm_means,
                                   Scalar reward_stddev, Seed seed)
    : means_(std::move(arm_means)), stddev_(reward_stddev), rng_(seed) {
  if (means_.empty()) {
    throw std::invalid_argument("MultiArmedBandit requires at least one arm");
  }
  for (Scalar m : means_) {
    core::check_finite(m, "arm_mean");
  }
  core::check_non_negative(stddev_, "reward_stddev");

  auto it = std::max_element(means_.begin(), means_.end());
  optimal_action_ = static_cast<ActionId>(std::distance(means_.begin(), it));
}

void MultiArmedBandit::seed(Seed new_seed) { rng_.seed(new_seed); }

StateId MultiArmedBandit::reset() { return 0; }

DiscreteOutcome MultiArmedBandit::step(ActionId action) {
  core::check_index_bounds(action, num_actions(), "action");
  const Scalar rew = rng_.normal(means_[static_cast<usize>(action)], stddev_);
  return DiscreteOutcome{
      .next_state = 0,
      .reward = rew,
      .flags = StepFlags{.terminated = false, .truncated = false},
  };
}

// --- 2. GridWorld ---

GridWorld::GridWorld(i64 rows, i64 cols, std::pair<i64, i64> start,
                     std::pair<i64, i64> goal,
                     std::vector<std::pair<i64, i64>> obstacles,
                     std::vector<std::pair<i64, i64>> pits, Scalar step_reward,
                     Scalar goal_reward, Scalar pit_reward, Scalar slip_prob,
                     i64 max_steps, Seed seed)
    : rows_(rows), cols_(cols),
      env_(build_mdp(rows, cols, start, goal, obstacles, pits, step_reward,
                     goal_reward, pit_reward, slip_prob),
           max_steps, seed) {}

StateId GridWorld::coord_to_state(i64 row, i64 col) const {
  core::check_index_bounds(row, rows_, "row");
  core::check_index_bounds(col, cols_, "col");
  return row * cols_ + col;
}

std::pair<i64, i64> GridWorld::state_to_coord(StateId state) const {
  core::check_index_bounds(state, num_states(), "state");
  return {state / cols_, state % cols_};
}

TabularMDP GridWorld::build_mdp(
    i64 rows, i64 cols, std::pair<i64, i64> start, std::pair<i64, i64> goal,
    const std::vector<std::pair<i64, i64>> &obstacles,
    const std::vector<std::pair<i64, i64>> &pits, Scalar step_reward,
    Scalar goal_reward, Scalar pit_reward, Scalar slip_prob) {
  if (rows <= 0 || cols <= 0) {
    throw std::invalid_argument("GridWorld rows and cols must be positive");
  }
  core::check_probability(slip_prob, "slip_prob");
  core::check_finite(step_reward, "step_reward");
  core::check_finite(goal_reward, "goal_reward");
  core::check_finite(pit_reward, "pit_reward");

  auto check_coord = [&](std::pair<i64, i64> p, std::string_view name) {
    core::check_index_bounds(p.first, rows, name);
    core::check_index_bounds(p.second, cols, name);
  };
  check_coord(start, "start");
  check_coord(goal, "goal");
  if (start == goal) {
    throw std::invalid_argument("GridWorld start and goal must be distinct");
  }

  std::set<std::pair<i64, i64>> obstacle_set;
  for (const auto &obs : obstacles) {
    check_coord(obs, "obstacle");
    if (obs == start || obs == goal) {
      throw std::invalid_argument(
          "GridWorld obstacle cannot overlap start or goal");
    }
    obstacle_set.insert(obs);
  }

  std::set<std::pair<i64, i64>> pit_set;
  for (const auto &pit : pits) {
    check_coord(pit, "pit");
    if (pit == start || pit == goal || obstacle_set.count(pit) > 0) {
      throw std::invalid_argument(
          "GridWorld pit cannot overlap start, goal, or obstacle");
    }
    pit_set.insert(pit);
  }

  const i64 S = rows * cols;
  const i64 A = 4;
  const usize total = static_cast<usize>(S * A * S);

  std::vector<Scalar> probs(total, 0.0);
  std::vector<Scalar> rewards(total, 0.0);
  std::vector<u8> terminals(static_cast<usize>(S), 0);
  std::vector<Scalar> init_dist(static_cast<usize>(S), 0.0);

  const StateId start_id = start.first * cols + start.second;
  const StateId goal_id = goal.first * cols + goal.second;
  init_dist[static_cast<usize>(start_id)] = 1.0;
  terminals[static_cast<usize>(goal_id)] = 1;
  for (const auto &pit : pit_set) {
    terminals[static_cast<usize>(pit.first * cols + pit.second)] = 1;
  }

  auto idx = [&](StateId s, ActionId a, StateId sn) -> usize {
    return (static_cast<usize>(s) * static_cast<usize>(A) +
            static_cast<usize>(a)) *
               static_cast<usize>(S) +
           static_cast<usize>(sn);
  };

  for (i64 r = 0; r < rows; ++r) {
    for (i64 c = 0; c < cols; ++c) {
      const StateId s = r * cols + c;
      if (terminals[static_cast<usize>(s)] != 0) {
        for (ActionId a = 0; a < A; ++a) {
          probs[idx(s, a, s)] = 1.0;
        }
        continue;
      }
      if (obstacle_set.count({r, c}) > 0) {
        for (ActionId a = 0; a < A; ++a) {
          probs[idx(s, a, s)] = 1.0;
          rewards[idx(s, a, s)] = step_reward;
        }
        continue;
      }

      for (ActionId a = 0; a < A; ++a) {
        // Intended action gets (1 - slip_prob); perpendicular actions share
        // slip_prob equally
        const ActionId perp1 = (a + 1) % 4;
        const ActionId perp2 = (a + 3) % 4;
        const std::array<std::pair<ActionId, Scalar>, 3> outcomes{{
            {a, 1.0 - slip_prob},
            {perp1, 0.5 * slip_prob},
            {perp2, 0.5 * slip_prob},
        }};

        for (const auto &[exec_a, p] : outcomes) {
          if (p <= 0.0) {
            continue;
          }
          auto [nr, nc] = step_grid_coord(r, c, exec_a, rows, cols);
          if (obstacle_set.count({nr, nc}) > 0) {
            nr = r;
            nc = c;
          }
          const StateId sn = nr * cols + nc;
          Scalar rew = step_reward;
          if (sn == goal_id) {
            rew = goal_reward;
          } else if (pit_set.count({nr, nc}) > 0) {
            rew = pit_reward;
          }

          const usize flat = idx(s, a, sn);
          const Scalar old_p = probs[flat];
          const Scalar new_p = old_p + p;
          // Weighted average reward if two outcomes land on the same next state
          rewards[flat] = (old_p * rewards[flat] + p * rew) / new_p;
          probs[flat] = new_p;
        }
      }
    }
  }

  return TabularMDP(S, A, std::move(probs), std::move(rewards),
                    std::move(terminals), std::move(init_dist), 0.99);
}

// --- 3. FrozenLake ---

FrozenLake::FrozenLake(bool is_slippery, i64 map_size, i64 max_steps, Seed seed)
    : is_slippery_(is_slippery),
      env_(build_mdp(is_slippery, map_size, rows_, cols_), max_steps, seed) {}

TabularMDP FrozenLake::build_mdp(bool is_slippery, i64 map_size, i64 &out_rows,
                                 i64 &out_cols) {
  std::vector<std::string> grid;
  if (map_size == 4) {
    grid = {
        "SFFF",
        "FHFH",
        "FFFH",
        "HFFG",
    };
  } else if (map_size == 8) {
    grid = {
        "SFFFFFFF", "FFFFFFFF", "FFFHFFFF", "FFFFFHFF",
        "FFFHFFFF", "FHHFFFHF", "FHFFHFHF", "FFFHFFFG",
    };
  } else {
    throw std::invalid_argument("FrozenLake map_size must be 4 or 8");
  }

  out_rows = static_cast<i64>(grid.size());
  out_cols = static_cast<i64>(grid[0].size());
  const i64 S = out_rows * out_cols;
  const i64 A = 4;
  const usize total = static_cast<usize>(S * A * S);

  std::vector<Scalar> probs(total, 0.0);
  std::vector<Scalar> rewards(total, 0.0);
  std::vector<u8> terminals(static_cast<usize>(S), 0);
  std::vector<Scalar> init_dist(static_cast<usize>(S), 0.0);

  auto idx = [&](StateId s, ActionId a, StateId sn) -> usize {
    return (static_cast<usize>(s) * static_cast<usize>(A) +
            static_cast<usize>(a)) *
               static_cast<usize>(S) +
           static_cast<usize>(sn);
  };

  for (i64 r = 0; r < out_rows; ++r) {
    for (i64 c = 0; c < out_cols; ++c) {
      const StateId s = r * out_cols + c;
      const char tile = grid[static_cast<usize>(r)][static_cast<usize>(c)];
      if (tile == 'S') {
        init_dist[static_cast<usize>(s)] = 1.0;
      }
      if (tile == 'H' || tile == 'G') {
        terminals[static_cast<usize>(s)] = 1;
        for (ActionId a = 0; a < A; ++a) {
          probs[idx(s, a, s)] = 1.0;
        }
        continue;
      }

      for (ActionId a = 0; a < A; ++a) {
        if (!is_slippery) {
          const auto [nr, nc] = step_grid_coord(r, c, a, out_rows, out_cols);
          const StateId sn = nr * out_cols + nc;
          const char next_tile =
              grid[static_cast<usize>(nr)][static_cast<usize>(nc)];
          probs[idx(s, a, sn)] = 1.0;
          rewards[idx(s, a, sn)] = (next_tile == 'G') ? 1.0 : 0.0;
        } else {
          // Standard FrozenLake: 1/3 each for (a - 1), a, (a + 1)
          const std::array<ActionId, 3> candidates{(a + 3) % 4, a, (a + 1) % 4};
          for (ActionId exec_a : candidates) {
            const auto [nr, nc] =
                step_grid_coord(r, c, exec_a, out_rows, out_cols);
            const StateId sn = nr * out_cols + nc;
            const char next_tile =
                grid[static_cast<usize>(nr)][static_cast<usize>(nc)];
            const usize flat = idx(s, a, sn);
            probs[flat] += 1.0 / 3.0;
            if (next_tile == 'G') {
              rewards[flat] = 1.0;
            }
          }
        }
      }
    }
  }

  return TabularMDP(S, A, std::move(probs), std::move(rewards),
                    std::move(terminals), std::move(init_dist), 0.99);
}

// --- 4. CliffWalking ---

CliffWalking::CliffWalking(i64 max_steps, Seed seed)
    : env_(build_mdp(), max_steps, seed) {}

TabularMDP CliffWalking::build_mdp() {
  constexpr i64 rows = 4;
  constexpr i64 cols = 12;
  constexpr i64 S = rows * cols;
  constexpr i64 A = 4;
  constexpr usize total = static_cast<usize>(S * A * S);

  std::vector<Scalar> probs(total, 0.0);
  std::vector<Scalar> rewards(total, 0.0);
  std::vector<u8> terminals(static_cast<usize>(S), 0);
  std::vector<Scalar> init_dist(static_cast<usize>(S), 0.0);

  const StateId start_state = 3 * cols + 0; // (3, 0)
  const StateId goal_state = 3 * cols + 11; // (3, 11)
  init_dist[static_cast<usize>(start_state)] = 1.0;
  terminals[static_cast<usize>(goal_state)] = 1;

  auto idx = [&](StateId s, ActionId a, StateId sn) -> usize {
    return (static_cast<usize>(s) * static_cast<usize>(A) +
            static_cast<usize>(a)) *
               static_cast<usize>(S) +
           static_cast<usize>(sn);
  };

  for (i64 r = 0; r < rows; ++r) {
    for (i64 c = 0; c < cols; ++c) {
      const StateId s = r * cols + c;
      if (s == goal_state) {
        for (ActionId a = 0; a < A; ++a) {
          probs[idx(s, a, s)] = 1.0;
        }
        continue;
      }
      for (ActionId a = 0; a < A; ++a) {
        const auto [nr, nc] = step_grid_coord(r, c, a, rows, cols);
        const bool is_cliff = (nr == 3 && nc >= 1 && nc <= 10);
        if (is_cliff) {
          // Sutton & Barto: stepping onto the cliff incurs -100 reward and
          // resets to start
          probs[idx(s, a, start_state)] = 1.0;
          rewards[idx(s, a, start_state)] = -100.0;
        } else {
          const StateId sn = nr * cols + nc;
          probs[idx(s, a, sn)] = 1.0;
          rewards[idx(s, a, sn)] = -1.0;
        }
      }
    }
  }

  return TabularMDP(S, A, std::move(probs), std::move(rewards),
                    std::move(terminals), std::move(init_dist), 1.0);
}

} // namespace phala::env
