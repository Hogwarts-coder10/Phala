// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 V SS Karthik

#pragma once

#include <memory>
#include <span>
#include <string>
#include <vector>

#include "phala/agents/agent_types.hpp"
#include "phala/agents/trace_agents.hpp"
#include "phala/core/types.hpp"
#include "phala/env/continuous.hpp"
#include "phala/features/linear_features.hpp"
#include "phala/policies/policy.hpp"
#include "phala/random/rng.hpp"

namespace phala::agents {

struct LinearActionExplanation {
  ActionId action{core::kInvalidAction};
  Scalar q_value{0.0};
  Scalar advantage{0.0};
  Scalar policy_prob{0.0};
  bool is_greedy{false};
};

struct LinearStateExplanation {
  std::vector<Scalar> state{};
  Scalar state_value{0.0};
  ActionId greedy_action{core::kInvalidAction};
  Scalar policy_entropy{0.0};
  Scalar feature_l2_norm{0.0};
  i64 active_feature_count{0};
  std::vector<LinearActionExplanation> actions{};
  std::string summary{};
};

// Semi-Gradient SARSA(lambda) with Linear Function Approximation
class SemiGradientSarsaLambdaAgent {
public:
  SemiGradientSarsaLambdaAgent(
      std::shared_ptr<features::FeatureExtractor> extractor, i64 num_actions,
      Scalar learning_rate = 0.05, Scalar discount_factor = 0.99,
      Scalar lambda = 0.8, TraceMode trace_mode = TraceMode::Replacing,
      EpsilonSchedule schedule = {}, Seed seed = random::Rng::default_seed(),
      std::shared_ptr<policies::Policy> policy = nullptr);

  void seed(Seed new_seed);
  void reset_parameters();
  void reset_traces() noexcept;

  [[nodiscard]] i64 state_dim() const noexcept {
    return extractor_->state_dim();
  }
  [[nodiscard]] i64 num_features() const noexcept {
    return extractor_->num_features();
  }
  [[nodiscard]] i64 num_actions() const noexcept { return num_actions_; }
  [[nodiscard]] Scalar learning_rate() const noexcept { return alpha_; }
  [[nodiscard]] Scalar discount_factor() const noexcept { return gamma_; }
  [[nodiscard]] Scalar lambda() const noexcept { return lambda_; }
  [[nodiscard]] TraceMode trace_mode() const noexcept { return trace_mode_; }
  [[nodiscard]] Scalar current_epsilon() const noexcept {
    return current_epsilon_;
  }
  [[nodiscard]] std::shared_ptr<features::FeatureExtractor>
  feature_extractor() const noexcept {
    return extractor_;
  }
  [[nodiscard]] std::shared_ptr<policies::Policy> policy() const noexcept {
    return policy_;
  }
  [[nodiscard]] const TrainingHistory &history() const noexcept {
    return history_;
  }

  // Row-major (num_actions, num_features) weight matrix W
  [[nodiscard]] const std::vector<Scalar> &weights() const noexcept {
    return weights_;
  }
  // Row-major (num_actions, num_features) eligibility trace matrix Z
  [[nodiscard]] const std::vector<Scalar> &eligibility_traces() const noexcept {
    return traces_;
  }

  [[nodiscard]] std::vector<Scalar>
  q_values(std::span<const Scalar> state) const;
  [[nodiscard]] Scalar q_value(std::span<const Scalar> state,
                               ActionId action) const;
  [[nodiscard]] ActionId greedy_action(std::span<const Scalar> state) const;
  [[nodiscard]] ActionId select_action(std::span<const Scalar> state);
  [[nodiscard]] ActionId predict(std::span<const Scalar> state,
                                 bool deterministic = true);

  Scalar update_step(std::span<const Scalar> state, ActionId action,
                     Scalar reward, std::span<const Scalar> next_state,
                     ActionId next_action, StepFlags flags);

  void fit(env::ContinuousEnvironment &env, i64 episodes,
           i64 max_steps_per_episode = 500);

  [[nodiscard]] LinearStateExplanation
  explain_state(std::span<const Scalar> state) const;

private:
  void touch_trace(usize flat_idx, Scalar grad_val);
  void decay_and_prune_traces(Scalar factor);
  void sync_policy_episode(i64 global_ep);

  std::shared_ptr<features::FeatureExtractor> extractor_;
  i64 num_actions_;
  i64 num_features_;
  Scalar alpha_;
  Scalar gamma_;
  Scalar lambda_;
  TraceMode trace_mode_;
  EpsilonSchedule schedule_;
  Scalar current_epsilon_;
  random::Rng rng_;
  std::shared_ptr<policies::Policy> policy_;
  bool uses_default_epsilon_policy_{true};

  std::vector<Scalar> weights_;
  std::vector<Scalar> traces_;
  std::vector<usize> active_indices_;
  std::vector<u8> in_active_;

  mutable std::vector<features::FeatureActivation> sparse_buf_;
  mutable std::vector<Scalar> dense_buf_;
  TrainingHistory history_{};
};

} // namespace phala::agents
