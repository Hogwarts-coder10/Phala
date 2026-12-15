// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 V SS Karthik

#pragma once

#include <queue>
#include <span>
#include <utility>
#include <vector>

#include "phala/agents/agent_types.hpp"
#include "phala/agents/tabular_agents.hpp"
#include "phala/core/types.hpp"
#include "phala/env/environment.hpp"
#include "phala/random/rng.hpp"

namespace phala::agents {

struct LearnedTransitionInfo {
  ActionId action{core::kInvalidAction};
  bool known{false};
  StateId next_state{core::kInvalidState};
  Scalar reward{0.0};
  bool terminated{false};
};

struct DynaQStateExplanation {
  TabularStateExplanation base{};
  std::vector<LearnedTransitionInfo> model_predictions{};
};

// 1. On-Policy n-Step SARSA (bridging TD(0) at n=1 and Monte Carlo as n -> inf)
class NStepSarsaAgent final : public BaseTabularAgent {
public:
  NStepSarsaAgent(i64 num_states, i64 num_actions, i64 n_steps = 4,
                  Scalar learning_rate = 0.1, Scalar discount_factor = 0.99,
                  EpsilonSchedule schedule = {},
                  Seed seed = random::Rng::default_seed(),
                  std::shared_ptr<policies::Policy> policy = nullptr);

  void fit(env::DiscreteEnvironment &env, i64 episodes,
           i64 max_steps_per_episode = 1000) override;

  Scalar update_episode(std::span<const DiscreteTransition> trajectory,
                        ActionId terminal_next_action = 0);

  [[nodiscard]] i64 n_steps() const noexcept { return n_steps_; }
  [[nodiscard]] Scalar learning_rate() const noexcept { return alpha_; }

private:
  i64 n_steps_;
  Scalar alpha_;
};

// 2. Tabular Dyna-Q (Direct Q-Learning + Empirical World Model + k Planning
// Sweeps/Step)
class DynaQAgent final : public BaseTabularAgent {
public:
  DynaQAgent(i64 num_states, i64 num_actions, i64 planning_steps = 10,
             Scalar learning_rate = 0.1, Scalar discount_factor = 0.99,
             EpsilonSchedule schedule = {},
             Seed seed = random::Rng::default_seed(),
             std::shared_ptr<policies::Policy> policy = nullptr);

  void reset_parameters() override;
  void fit(env::DiscreteEnvironment &env, i64 episodes,
           i64 max_steps_per_episode = 1000) override;

  Scalar update_step(StateId s, ActionId a, Scalar reward, StateId s_next,
                     StepFlags flags);

  [[nodiscard]] i64 planning_steps() const noexcept { return planning_steps_; }
  [[nodiscard]] Scalar learning_rate() const noexcept { return alpha_; }
  [[nodiscard]] usize observed_pair_count() const noexcept {
    return observed_pairs_.size();
  }

  [[nodiscard]] const std::vector<u8> &model_known() const noexcept {
    return model_known_;
  }
  [[nodiscard]] const std::vector<StateId> &model_next_state() const noexcept {
    return model_next_state_;
  }
  [[nodiscard]] const std::vector<Scalar> &model_reward() const noexcept {
    return model_reward_;
  }
  [[nodiscard]] const std::vector<u8> &model_terminated() const noexcept {
    return model_terminated_;
  }

  [[nodiscard]] DynaQStateExplanation explain_dyna_state(StateId state) const;

private:
  i64 planning_steps_;
  Scalar alpha_;

  std::vector<u8> model_known_;
  std::vector<StateId> model_next_state_;
  std::vector<Scalar> model_reward_;
  std::vector<u8> model_terminated_;
  std::vector<std::pair<StateId, ActionId>> observed_pairs_;
};

// 3. Prioritized Sweeping (Bellman-error priority queue + reverse predecessor
// backups)
class PrioritizedSweepingAgent final : public BaseTabularAgent {
public:
  struct PriorityEntry {
    Scalar priority{0.0};
    u64 sequence{0};
    StateId state{core::kInvalidState};
    ActionId action{core::kInvalidAction};

    [[nodiscard]] bool operator<(const PriorityEntry &other) const noexcept {
      if (priority != other.priority) {
        return priority < other.priority;
      }
      return sequence > other.sequence; // FIFO tie-breaking for equal priority
    }
  };

  PrioritizedSweepingAgent(i64 num_states, i64 num_actions,
                           i64 planning_steps = 10,
                           Scalar priority_threshold = 1e-4,
                           Scalar learning_rate = 0.1,
                           Scalar discount_factor = 0.99,
                           EpsilonSchedule schedule = {},
                           Seed seed = random::Rng::default_seed(),
                           std::shared_ptr<policies::Policy> policy = nullptr);

  void reset_parameters() override;
  void fit(env::DiscreteEnvironment &env, i64 episodes,
           i64 max_steps_per_episode = 1000) override;

  Scalar update_step(StateId s, ActionId a, Scalar reward, StateId s_next,
                     StepFlags flags);

  [[nodiscard]] i64 planning_steps() const noexcept { return planning_steps_; }
  [[nodiscard]] Scalar priority_threshold() const noexcept { return theta_; }
  [[nodiscard]] Scalar learning_rate() const noexcept { return alpha_; }
  [[nodiscard]] usize observed_pair_count() const noexcept {
    return observed_pair_count_;
  }
  [[nodiscard]] usize queue_size() const noexcept { return pqueue_.size(); }

  [[nodiscard]] const std::vector<u8> &model_known() const noexcept {
    return model_known_;
  }
  [[nodiscard]] const std::vector<StateId> &model_next_state() const noexcept {
    return model_next_state_;
  }
  [[nodiscard]] const std::vector<Scalar> &model_reward() const noexcept {
    return model_reward_;
  }
  [[nodiscard]] const std::vector<u8> &model_terminated() const noexcept {
    return model_terminated_;
  }

  [[nodiscard]] DynaQStateExplanation explain_dyna_state(StateId state) const;

private:
  void push_if_above_threshold(StateId s, ActionId a, Scalar priority);

  i64 planning_steps_;
  Scalar theta_;
  Scalar alpha_;
  usize observed_pair_count_{0};
  u64 next_seq_{0};

  std::vector<u8> model_known_;
  std::vector<StateId> model_next_state_;
  std::vector<Scalar> model_reward_;
  std::vector<u8> model_terminated_;
  std::vector<Scalar> latest_priority_;
  std::vector<std::vector<std::pair<StateId, ActionId>>> predecessors_;
  std::priority_queue<PriorityEntry> pqueue_;
};

} // namespace phala::agents
