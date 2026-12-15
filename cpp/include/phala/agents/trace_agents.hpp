// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 V SS Karthik

#pragma once

#include <memory>
#include <vector>

#include "phala/agents/agent_types.hpp"
#include "phala/agents/tabular_agents.hpp"
#include "phala/core/types.hpp"
#include "phala/env/environment.hpp"
#include "phala/policies/policy.hpp"
#include "phala/random/rng.hpp"

namespace phala::agents {

enum class TraceMode : u8 {
  Accumulating = 0,
  Replacing = 1,
};

// 1. On-Policy SARSA(lambda) with Backward-View Eligibility Traces
class SarsaLambdaAgent final : public BaseTabularAgent {
public:
  SarsaLambdaAgent(i64 num_states, i64 num_actions, Scalar learning_rate = 0.1,
                   Scalar discount_factor = 0.99, Scalar lambda = 0.8,
                   TraceMode trace_mode = TraceMode::Accumulating,
                   EpsilonSchedule schedule = {},
                   Seed seed = random::Rng::default_seed(),
                   std::shared_ptr<policies::Policy> policy = nullptr);

  void reset_parameters() override;
  void reset_traces() noexcept;

  void fit(env::DiscreteEnvironment &env, i64 episodes,
           i64 max_steps_per_episode = 1000) override;

  Scalar update_step(StateId s, ActionId a, Scalar reward, StateId s_next,
                     ActionId a_next, StepFlags flags);

  [[nodiscard]] Scalar learning_rate() const noexcept { return alpha_; }
  [[nodiscard]] Scalar lambda() const noexcept { return lambda_; }
  [[nodiscard]] TraceMode trace_mode() const noexcept { return trace_mode_; }
  [[nodiscard]] const std::vector<Scalar> &eligibility_traces() const noexcept {
    return traces_;
  }
  [[nodiscard]] usize active_trace_count() const noexcept {
    return active_indices_.size();
  }

  [[nodiscard]] TabularStateExplanation
  explain_state(StateId state) const override;

private:
  void touch_trace(usize idx);
  void decay_and_prune_traces(Scalar factor);

  Scalar alpha_;
  Scalar lambda_;
  TraceMode trace_mode_;

  std::vector<Scalar> traces_;
  std::vector<usize> active_indices_;
  std::vector<u8> in_active_;
};

// 2. Off-Policy Watkins's Q(lambda) (cuts eligibility traces on exploratory
// actions)
class WatkinsQLambdaAgent final : public BaseTabularAgent {
public:
  WatkinsQLambdaAgent(i64 num_states, i64 num_actions,
                      Scalar learning_rate = 0.1, Scalar discount_factor = 0.99,
                      Scalar lambda = 0.8,
                      TraceMode trace_mode = TraceMode::Accumulating,
                      EpsilonSchedule schedule = {},
                      Seed seed = random::Rng::default_seed(),
                      std::shared_ptr<policies::Policy> policy = nullptr);

  void reset_parameters() override;
  void reset_traces() noexcept;

  void fit(env::DiscreteEnvironment &env, i64 episodes,
           i64 max_steps_per_episode = 1000) override;

  // Updates Q along active traces and zeroes traces if a_next is non-greedy
  Scalar update_step(StateId s, ActionId a, Scalar reward, StateId s_next,
                     ActionId a_next, StepFlags flags);

  [[nodiscard]] Scalar learning_rate() const noexcept { return alpha_; }
  [[nodiscard]] Scalar lambda() const noexcept { return lambda_; }
  [[nodiscard]] TraceMode trace_mode() const noexcept { return trace_mode_; }
  [[nodiscard]] const std::vector<Scalar> &eligibility_traces() const noexcept {
    return traces_;
  }
  [[nodiscard]] usize active_trace_count() const noexcept {
    return active_indices_.size();
  }

  [[nodiscard]] TabularStateExplanation
  explain_state(StateId state) const override;

private:
  void touch_trace(usize idx);
  void decay_and_prune_traces(Scalar factor);

  Scalar alpha_;
  Scalar lambda_;
  TraceMode trace_mode_;

  std::vector<Scalar> traces_;
  std::vector<usize> active_indices_;
  std::vector<u8> in_active_;
};

} // namespace phala::agents
