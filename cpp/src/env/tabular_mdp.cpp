// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 V SS Karthik

#include "phala/env/tabular_mdp.hpp"

#include <cmath>
#include <stdexcept>

#include "phala/core/validation.hpp"

namespace phala::env {

TabularMDP::TabularMDP(i64 num_states, i64 num_actions,
                       std::vector<Scalar> transition_probs,
                       std::vector<Scalar> rewards,
                       std::vector<u8> terminal_mask,
                       std::vector<Scalar> initial_dist, Scalar discount_factor)
    : num_states_(num_states), num_actions_(num_actions),
      gamma_(discount_factor), probs_(std::move(transition_probs)),
      rewards_(std::move(rewards)), terminal_(std::move(terminal_mask)),
      initial_dist_(std::move(initial_dist)) {
  validate();
}

void TabularMDP::validate() {
  if (num_states_ <= 0) {
    throw std::invalid_argument("TabularMDP num_states must be positive");
  }
  if (num_actions_ <= 0) {
    throw std::invalid_argument("TabularMDP num_actions must be positive");
  }
  core::check_discount_factor(gamma_);

  const usize s = static_cast<usize>(num_states_);
  const usize a = static_cast<usize>(num_actions_);
  const usize expected_size = s * a * s;

  if (probs_.size() != expected_size) {
    throw std::invalid_argument("transition_probs size must equal S * A * S");
  }
  if (rewards_.size() != expected_size) {
    throw std::invalid_argument("rewards size must equal S * A * S");
  }

  if (terminal_.empty()) {
    terminal_.assign(s, 0);
  } else if (terminal_.size() != s) {
    throw std::invalid_argument("terminal_mask size must equal S");
  }

  if (initial_dist_.empty()) {
    initial_dist_.assign(s, 0.0);
    initial_dist_[0] = 1.0;
  } else if (initial_dist_.size() != s) {
    throw std::invalid_argument("initial_dist size must equal S");
  }
  core::check_probability_distribution(initial_dist_, 1e-8, "initial_dist");

  for (usize i = 0; i < expected_size; ++i) {
    core::check_finite(rewards_[i], "reward");
  }

  // Validate every (s, a) transition row; enforce absorbing self-loops for
  // terminal states
  for (StateId st = 0; st < num_states_; ++st) {
    const bool term = terminal_[static_cast<usize>(st)] != 0;
    for (ActionId act = 0; act < num_actions_; ++act) {
      const usize row_offset =
          (static_cast<usize>(st) * a + static_cast<usize>(act)) * s;
      if (term) {
        for (StateId sn = 0; sn < num_states_; ++sn) {
          probs_[row_offset + static_cast<usize>(sn)] = (sn == st) ? 1.0 : 0.0;
          rewards_[row_offset + static_cast<usize>(sn)] = 0.0;
        }
      } else {
        std::span<const Scalar> row(probs_.data() + row_offset, s);
        core::check_probability_distribution(row, 1e-8, "transition_probs row");
      }
    }
  }
}

usize TabularMDP::flat_index(StateId s, ActionId a, StateId s_next) const {
  core::check_index_bounds(s, num_states_, "state");
  core::check_index_bounds(a, num_actions_, "action");
  core::check_index_bounds(s_next, num_states_, "next_state");
  return (static_cast<usize>(s) * static_cast<usize>(num_actions_) +
          static_cast<usize>(a)) *
             static_cast<usize>(num_states_) +
         static_cast<usize>(s_next);
}

bool TabularMDP::is_terminal(StateId state) const {
  core::check_index_bounds(state, num_states_, "state");
  return terminal_[static_cast<usize>(state)] != 0;
}

Scalar TabularMDP::prob(StateId s, ActionId a, StateId s_next) const {
  return probs_[flat_index(s, a, s_next)];
}

Scalar TabularMDP::reward(StateId s, ActionId a, StateId s_next) const {
  return rewards_[flat_index(s, a, s_next)];
}

Scalar TabularMDP::expected_reward(StateId s, ActionId a) const {
  core::check_index_bounds(s, num_states_, "state");
  core::check_index_bounds(a, num_actions_, "action");
  const usize row_offset =
      (static_cast<usize>(s) * static_cast<usize>(num_actions_) +
       static_cast<usize>(a)) *
      static_cast<usize>(num_states_);
  Scalar total = 0.0;
  for (usize sn = 0; sn < static_cast<usize>(num_states_); ++sn) {
    total += probs_[row_offset + sn] * rewards_[row_offset + sn];
  }
  return total;
}

std::vector<TransitionBranch> TabularMDP::branches(StateId s, ActionId a,
                                                   Scalar tol) const {
  core::check_index_bounds(s, num_states_, "state");
  core::check_index_bounds(a, num_actions_, "action");
  const usize row_offset =
      (static_cast<usize>(s) * static_cast<usize>(num_actions_) +
       static_cast<usize>(a)) *
      static_cast<usize>(num_states_);
  std::vector<TransitionBranch> out;
  for (StateId sn = 0; sn < num_states_; ++sn) {
    const Scalar p = probs_[row_offset + static_cast<usize>(sn)];
    if (p > tol) {
      out.push_back(TransitionBranch{
          .next_state = sn,
          .probability = p,
          .reward = rewards_[row_offset + static_cast<usize>(sn)],
      });
    }
  }
  return out;
}

MdpEnvironment::MdpEnvironment(TabularMDP mdp, i64 max_steps, Seed seed)
    : mdp_(std::move(mdp)), max_steps_(max_steps), rng_(seed) {
  if (max_steps_ <= 0) {
    throw std::invalid_argument("MdpEnvironment max_steps must be positive");
  }
  (void)reset();
}

void MdpEnvironment::seed(Seed new_seed) { rng_.seed(new_seed); }

StateId MdpEnvironment::reset() {
  state_ = static_cast<StateId>(rng_.categorical(mdp_.initial_dist()));
  steps_ = 0;
  episode_done_ = mdp_.is_terminal(state_);
  return state_;
}

DiscreteOutcome MdpEnvironment::step(ActionId action) {
  if (episode_done_) {
    throw std::logic_error(
        "Cannot step an episode that has already finished; call reset()");
  }
  core::check_index_bounds(action, mdp_.num_actions(), "action");

  const usize s = static_cast<usize>(mdp_.num_states());
  const usize row_offset =
      (static_cast<usize>(state_) * static_cast<usize>(mdp_.num_actions()) +
       static_cast<usize>(action)) *
      s;

  std::span<const Scalar> row_probs(mdp_.transition_probs().data() + row_offset,
                                    s);
  const StateId next_state = static_cast<StateId>(rng_.categorical(row_probs));
  const Scalar rew = mdp_.reward(state_, action, next_state);

  state_ = next_state;
  ++steps_;

  const bool term = mdp_.is_terminal(state_);
  const bool trunc = !term && (steps_ >= max_steps_);
  episode_done_ = term || trunc;

  return DiscreteOutcome{
      .next_state = state_,
      .reward = rew,
      .flags = StepFlags{.terminated = term, .truncated = trunc},
  };
}

} // namespace phala::env
