// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 V SS Karthik

#pragma once

#include <memory>
#include <span>
#include <vector>

#include "phala/agents/agent_types.hpp"
#include "phala/core/types.hpp"
#include "phala/env/environment.hpp"
#include "phala/policies/policy.hpp"
#include "phala/random/rng.hpp"

namespace phala::agents {

class BaseTabularAgent {
public:
  BaseTabularAgent(i64 num_states, i64 num_actions,
                   Scalar discount_factor = 0.99, EpsilonSchedule schedule = {},
                   Seed seed = random::Rng::default_seed(),
                   std::shared_ptr<policies::Policy> policy = nullptr);

  virtual ~BaseTabularAgent() = default;

  void seed(Seed new_seed);
  virtual void reset_parameters();

  [[nodiscard]] i64 num_states() const noexcept { return num_states_; }
  [[nodiscard]] i64 num_actions() const noexcept { return num_actions_; }
  [[nodiscard]] Scalar discount_factor() const noexcept { return gamma_; }
  [[nodiscard]] Scalar current_epsilon() const noexcept {
    return current_epsilon_;
  }
  [[nodiscard]] const EpsilonSchedule &epsilon_schedule() const noexcept {
    return schedule_;
  }
  [[nodiscard]] std::shared_ptr<policies::Policy> policy() const noexcept {
    return policy_;
  }
  [[nodiscard]] const TrainingHistory &history() const noexcept {
    return history_;
  }

  [[nodiscard]] const std::vector<Scalar> &q_table() const noexcept {
    return q_table_;
  }
  [[nodiscard]] const std::vector<i64> &visit_counts() const noexcept {
    return visits_;
  }

  [[nodiscard]] ActionId greedy_action(StateId state) const;
  [[nodiscard]] ActionId select_action(StateId state, Scalar epsilon);
  [[nodiscard]] ActionId select_policy_action(StateId state);
  [[nodiscard]] ActionId predict(StateId state, bool deterministic = true);

  virtual void fit(env::DiscreteEnvironment &env, i64 episodes,
                   i64 max_steps_per_episode = 1000) = 0;

  [[nodiscard]] virtual TabularStateExplanation
  explain_state(StateId state) const;

protected:
  [[nodiscard]] usize flat_index(StateId s, ActionId a) const;
  [[nodiscard]] std::span<const Scalar> state_q_row(StateId s) const;
  [[nodiscard]] Scalar max_q(StateId s) const;
  [[nodiscard]] Scalar expected_q(StateId s, Scalar epsilon) const;
  [[nodiscard]] Scalar policy_expected_q(StateId s) const;
  void sync_policy_episode(i64 global_ep);
  void validate_env_dimensions(const env::DiscreteEnvironment &env) const;

  i64 num_states_;
  i64 num_actions_;
  Scalar gamma_;
  EpsilonSchedule schedule_;
  Scalar current_epsilon_;
  random::Rng rng_;
  std::shared_ptr<policies::Policy> policy_;
  bool uses_default_epsilon_policy_{true};

  std::vector<Scalar> q_table_;
  std::vector<i64> visits_;
  TrainingHistory history_{};
};

// 1. Monte Carlo Control (First-Visit or Every-Visit epsilon-soft)
class MonteCarloAgent final : public BaseTabularAgent {
public:
  MonteCarloAgent(
      i64 num_states, i64 num_actions, Scalar discount_factor = 0.99,
      bool first_visit = true,
      Scalar step_size = -1.0, // < 0 uses exact 1/N(s,a) sample average
      EpsilonSchedule schedule = {}, Seed seed = random::Rng::default_seed(),
      std::shared_ptr<policies::Policy> policy = nullptr);

  void reset_parameters() override;
  void fit(env::DiscreteEnvironment &env, i64 episodes,
           i64 max_steps_per_episode = 1000) override;

  Scalar update_episode(std::span<const DiscreteTransition> trajectory);

  [[nodiscard]] bool first_visit() const noexcept { return first_visit_; }
  [[nodiscard]] Scalar step_size() const noexcept { return alpha_; }

private:
  bool first_visit_;
  Scalar alpha_;
  std::vector<i64> return_counts_;
};

// 1b. Off-Policy Monte Carlo Control (Ordinary or Weighted Importance Sampling)
class OffPolicyMonteCarloAgent final : public BaseTabularAgent {
public:
  OffPolicyMonteCarloAgent(i64 num_states, i64 num_actions,
                           Scalar discount_factor = 0.99, bool weighted = true,
                           EpsilonSchedule schedule = {},
                           Seed seed = random::Rng::default_seed(),
                           std::shared_ptr<policies::Policy> policy = nullptr);

  void reset_parameters() override;
  void fit(env::DiscreteEnvironment &env, i64 episodes,
           i64 max_steps_per_episode = 1000) override;

  Scalar update_episode(std::span<const DiscreteTransition> trajectory);

  [[nodiscard]] bool weighted() const noexcept { return weighted_; }
  [[nodiscard]] const std::vector<Scalar> &cumulative_weights() const noexcept {
    return c_weights_;
  }
  [[nodiscard]] TabularStateExplanation
  explain_state(StateId state) const override;

private:
  bool weighted_;
  std::vector<Scalar> c_weights_;
};

// 2. On-Policy SARSA (TD(0))
class SarsaAgent final : public BaseTabularAgent {
public:
  SarsaAgent(i64 num_states, i64 num_actions, Scalar learning_rate = 0.1,
             Scalar discount_factor = 0.99, EpsilonSchedule schedule = {},
             Seed seed = random::Rng::default_seed(),
             std::shared_ptr<policies::Policy> policy = nullptr);

  void fit(env::DiscreteEnvironment &env, i64 episodes,
           i64 max_steps_per_episode = 1000) override;

  Scalar update_step(StateId s, ActionId a, Scalar reward, StateId s_next,
                     ActionId a_next, StepFlags flags);

  [[nodiscard]] Scalar learning_rate() const noexcept { return alpha_; }

private:
  Scalar alpha_;
};

// 3. Off-Policy Q-Learning (TD(0))
class QLearningAgent final : public BaseTabularAgent {
public:
  QLearningAgent(i64 num_states, i64 num_actions, Scalar learning_rate = 0.1,
                 Scalar discount_factor = 0.99, EpsilonSchedule schedule = {},
                 Seed seed = random::Rng::default_seed(),
                 std::shared_ptr<policies::Policy> policy = nullptr);

  void fit(env::DiscreteEnvironment &env, i64 episodes,
           i64 max_steps_per_episode = 1000) override;

  Scalar update_step(StateId s, ActionId a, Scalar reward, StateId s_next,
                     StepFlags flags);

  [[nodiscard]] Scalar learning_rate() const noexcept { return alpha_; }

private:
  Scalar alpha_;
};

// 4. Expected SARSA (TD(0))
class ExpectedSarsaAgent final : public BaseTabularAgent {
public:
  ExpectedSarsaAgent(i64 num_states, i64 num_actions,
                     Scalar learning_rate = 0.1, Scalar discount_factor = 0.99,
                     EpsilonSchedule schedule = {},
                     Seed seed = random::Rng::default_seed(),
                     std::shared_ptr<policies::Policy> policy = nullptr);

  void fit(env::DiscreteEnvironment &env, i64 episodes,
           i64 max_steps_per_episode = 1000) override;

  Scalar update_step(StateId s, ActionId a, Scalar reward, StateId s_next,
                     StepFlags flags, Scalar policy_epsilon = -1.0);

  [[nodiscard]] Scalar learning_rate() const noexcept { return alpha_; }

private:
  Scalar alpha_;
};

// 5. Double Q-Learning (eliminates maximization bias with dual Q_A / Q_B
// tables)
class DoubleQLearningAgent final : public BaseTabularAgent {
public:
  DoubleQLearningAgent(i64 num_states, i64 num_actions,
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

  [[nodiscard]] Scalar learning_rate() const noexcept { return alpha_; }
  [[nodiscard]] const std::vector<Scalar> &q_table_a() const noexcept {
    return q_a_;
  }
  [[nodiscard]] const std::vector<Scalar> &q_table_b() const noexcept {
    return q_b_;
  }
  [[nodiscard]] TabularStateExplanation
  explain_state(StateId state) const override;

private:
  Scalar alpha_;
  std::vector<Scalar> q_a_;
  std::vector<Scalar> q_b_;
};

} // namespace phala::agents
