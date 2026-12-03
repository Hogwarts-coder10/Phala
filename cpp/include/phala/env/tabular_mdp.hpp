// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 V SS Karthik

#pragma once

#include <span>
#include <vector>

#include "phala/core/types.hpp"
#include "phala/env/environment.hpp"
#include "phala/random/rng.hpp"

namespace phala::env {

struct TransitionBranch {
  StateId next_state{core::kInvalidState};
  Scalar probability{0.0};
  Scalar reward{0.0};
};

class TabularMDP {
public:
  TabularMDP(i64 num_states, i64 num_actions,
             std::vector<Scalar> transition_probs, std::vector<Scalar> rewards,
             std::vector<u8> terminal_mask = {},
             std::vector<Scalar> initial_dist = {},
             Scalar discount_factor = 0.99);

  [[nodiscard]] i64 num_states() const noexcept { return num_states_; }
  [[nodiscard]] i64 num_actions() const noexcept { return num_actions_; }
  [[nodiscard]] Scalar discount_factor() const noexcept { return gamma_; }

  [[nodiscard]] bool is_terminal(StateId state) const;
  [[nodiscard]] Scalar prob(StateId s, ActionId a, StateId s_next) const;
  [[nodiscard]] Scalar reward(StateId s, ActionId a, StateId s_next) const;
  [[nodiscard]] Scalar expected_reward(StateId s, ActionId a) const;

  // Non-zero transition branches for white-box inspection / explainability
  [[nodiscard]] std::vector<TransitionBranch>
  branches(StateId s, ActionId a, Scalar tol = 1e-12) const;

  [[nodiscard]] const std::vector<Scalar> &transition_probs() const noexcept {
    return probs_;
  }
  [[nodiscard]] const std::vector<Scalar> &rewards() const noexcept {
    return rewards_;
  }
  [[nodiscard]] const std::vector<u8> &terminal_mask() const noexcept {
    return terminal_;
  }
  [[nodiscard]] const std::vector<Scalar> &initial_dist() const noexcept {
    return initial_dist_;
  }

  // Mutable accessors for zero-copy bindings
  [[nodiscard]] Scalar *mutable_probs_data() noexcept { return probs_.data(); }
  [[nodiscard]] Scalar *mutable_rewards_data() noexcept {
    return rewards_.data();
  }
  [[nodiscard]] u8 *mutable_terminal_data() noexcept {
    return terminal_.data();
  }
  [[nodiscard]] Scalar *mutable_initial_data() noexcept {
    return initial_dist_.data();
  }

private:
  [[nodiscard]] usize flat_index(StateId s, ActionId a, StateId s_next) const;
  void validate();

  i64 num_states_;
  i64 num_actions_;
  Scalar gamma_;
  std::vector<Scalar> probs_;
  std::vector<Scalar> rewards_;
  std::vector<u8> terminal_;
  std::vector<Scalar> initial_dist_;
};

class MdpEnvironment final : public DiscreteEnvironment {
public:
  explicit MdpEnvironment(TabularMDP mdp, i64 max_steps = 1000,
                          Seed seed = random::Rng::default_seed());

  void seed(Seed new_seed) override;
  StateId reset() override;
  DiscreteOutcome step(ActionId action) override;

  [[nodiscard]] i64 num_states() const noexcept override {
    return mdp_.num_states();
  }
  [[nodiscard]] i64 num_actions() const noexcept override {
    return mdp_.num_actions();
  }
  [[nodiscard]] StateId current_state() const noexcept override {
    return state_;
  }
  [[nodiscard]] i64 elapsed_steps() const noexcept { return steps_; }
  [[nodiscard]] i64 max_steps() const noexcept { return max_steps_; }
  [[nodiscard]] const TabularMDP &mdp() const noexcept { return mdp_; }

private:
  TabularMDP mdp_;
  i64 max_steps_;
  random::Rng rng_;
  StateId state_{0};
  i64 steps_{0};
  bool episode_done_{true};
};

} // namespace phala::env
