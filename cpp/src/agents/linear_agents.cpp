// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 V SS Karthik

#include "phala/agents/linear_agents.hpp"

#include <algorithm>
#include <cmath>
#include <sstream>
#include <stdexcept>

namespace phala::agents {

SemiGradientSarsaLambdaAgent::SemiGradientSarsaLambdaAgent(
    std::shared_ptr<features::FeatureExtractor> extractor, i64 num_actions,
    Scalar learning_rate, Scalar discount_factor, Scalar lambda,
    TraceMode trace_mode, EpsilonSchedule schedule, Seed seed,
    std::shared_ptr<policies::Policy> policy)
    : extractor_(std::move(extractor)), num_actions_(num_actions),
      alpha_(learning_rate), gamma_(discount_factor), lambda_(lambda),
      trace_mode_(trace_mode), schedule_(schedule),
      current_epsilon_(schedule.initial_epsilon), rng_(seed) {
  if (!extractor_) {
    throw std::invalid_argument(
        "SemiGradientSarsaLambdaAgent requires a FeatureExtractor");
  }
  if (num_actions_ <= 0) {
    throw std::invalid_argument("num_actions must be > 0");
  }
  if (!(alpha_ > 0.0)) {
    throw std::invalid_argument("learning_rate must be > 0");
  }
  if (gamma_ < 0.0 || gamma_ > 1.0) {
    throw std::invalid_argument("discount_factor must be in [0, 1]");
  }
  if (lambda_ < 0.0 || lambda_ > 1.0) {
    throw std::invalid_argument("lambda must be in [0, 1]");
  }

  num_features_ = extractor_->num_features();
  const usize total_params =
      static_cast<usize>(num_actions_) * static_cast<usize>(num_features_);
  weights_.assign(total_params, 0.0);
  traces_.assign(total_params, 0.0);
  in_active_.assign(total_params, 0);
  dense_buf_.assign(static_cast<usize>(num_features_), 0.0);

  if (policy) {
    if (policy->num_actions() != num_actions_) {
      throw std::invalid_argument(
          "Policy num_actions does not match agent num_actions");
    }
    policy_ = std::move(policy);
    uses_default_epsilon_policy_ = false;
  } else {
    policies::ParameterSchedule pol_sched{};
    pol_sched.initial = schedule_.initial_epsilon;
    pol_sched.minimum = schedule_.min_epsilon;
    pol_sched.decay_rate = schedule_.decay_rate;
    pol_sched.mode = (schedule_.mode == DecayMode::Linear)
                         ? decltype(pol_sched.mode)::Linear
                         : decltype(pol_sched.mode)::Exponential;
    pol_sched.decay_steps = schedule_.decay_steps;

    policy_ = std::make_shared<policies::EpsilonGreedyPolicy>(num_actions_,
                                                              pol_sched, seed);
    uses_default_epsilon_policy_ = true;
  }
}

void SemiGradientSarsaLambdaAgent::seed(Seed new_seed) {
  rng_.seed(new_seed);
  if (policy_) {
    policy_->seed(new_seed);
  }
}

void SemiGradientSarsaLambdaAgent::reset_parameters() {
  std::fill(weights_.begin(), weights_.end(), 0.0);
  reset_traces();
  history_ = TrainingHistory{};
  current_epsilon_ = schedule_.initial_epsilon;
  if (policy_) {
    policy_->reset();
  }
}

void SemiGradientSarsaLambdaAgent::reset_traces() noexcept {
  for (usize idx : active_indices_) {
    traces_[idx] = 0.0;
    in_active_[idx] = 0;
  }
  active_indices_.clear();
}

void SemiGradientSarsaLambdaAgent::touch_trace(usize flat_idx,
                                               Scalar grad_val) {
  if (!in_active_[flat_idx]) {
    in_active_[flat_idx] = 1;
    active_indices_.push_back(flat_idx);
  }
  if (trace_mode_ == TraceMode::Replacing) {
    traces_[flat_idx] = grad_val;
  } else {
    traces_[flat_idx] += grad_val;
  }
}

void SemiGradientSarsaLambdaAgent::decay_and_prune_traces(Scalar factor) {
  constexpr Scalar kPruneEps = 1e-10;
  usize write_pos = 0;
  for (usize i = 0; i < active_indices_.size(); ++i) {
    const usize idx = active_indices_[i];
    traces_[idx] *= factor;
    if (std::abs(traces_[idx]) >= kPruneEps) {
      active_indices_[write_pos++] = idx;
    } else {
      traces_[idx] = 0.0;
      in_active_[idx] = 0;
    }
  }
  active_indices_.resize(write_pos);
}

void SemiGradientSarsaLambdaAgent::sync_policy_episode(i64 global_ep) {
  if (global_ep > 0 && policy_) {
    policy_->on_episode_end();
  }
  if (uses_default_epsilon_policy_) {
    current_epsilon_ = schedule_.value_at(global_ep);
  }
}

std::vector<Scalar>
SemiGradientSarsaLambdaAgent::q_values(std::span<const Scalar> state) const {
  std::vector<Scalar> q(static_cast<usize>(num_actions_), 0.0);
  const usize nf = static_cast<usize>(num_features_);

  if (extractor_->is_sparse()) {
    extractor_->extract_sparse(state, sparse_buf_);
    for (i64 a = 0; a < num_actions_; ++a) {
      const usize row_offset = static_cast<usize>(a) * nf;
      Scalar acc = 0.0;
      for (const auto &feat : sparse_buf_) {
        acc += weights_[row_offset + feat.index] * feat.value;
      }
      q[static_cast<usize>(a)] = acc;
    }
  } else {
    extractor_->extract_dense(state, dense_buf_);
    for (i64 a = 0; a < num_actions_; ++a) {
      const usize row_offset = static_cast<usize>(a) * nf;
      Scalar acc = 0.0;
      for (usize f = 0; f < nf; ++f) {
        acc += weights_[row_offset + f] * dense_buf_[f];
      }
      q[static_cast<usize>(a)] = acc;
    }
  }
  return q;
}

Scalar SemiGradientSarsaLambdaAgent::q_value(std::span<const Scalar> state,
                                             ActionId action) const {
  if (action < 0 || action >= num_actions_) {
    throw std::out_of_range(
        "Action out of range in SemiGradientSarsaLambdaAgent::q_value");
  }
  return q_values(state)[static_cast<usize>(action)];
}

ActionId SemiGradientSarsaLambdaAgent::greedy_action(
    std::span<const Scalar> state) const {
  const auto q = q_values(state);
  ActionId best_a = 0;
  Scalar best_q = q[0];
  for (i64 a = 1; a < num_actions_; ++a) {
    if (q[static_cast<usize>(a)] > best_q) {
      best_q = q[static_cast<usize>(a)];
      best_a = a;
    }
  }
  return best_a;
}

ActionId
SemiGradientSarsaLambdaAgent::select_action(std::span<const Scalar> state) {
  const auto q = q_values(state);
  return policy_->select_action(q);
}

ActionId SemiGradientSarsaLambdaAgent::predict(std::span<const Scalar> state,
                                               bool deterministic) {
  if (deterministic) {
    return greedy_action(state);
  }
  return select_action(state);
}

Scalar SemiGradientSarsaLambdaAgent::update_step(
    std::span<const Scalar> state, ActionId action, Scalar reward,
    std::span<const Scalar> next_state, ActionId next_action, StepFlags flags) {
  if (action < 0 || action >= num_actions_) {
    throw std::out_of_range("Action out of range in update_step");
  }

  const usize nf = static_cast<usize>(num_features_);
  const usize row_offset = static_cast<usize>(action) * nf;

  Scalar q_sa = 0.0;
  if (extractor_->is_sparse()) {
    extractor_->extract_sparse(state, sparse_buf_);
    for (const auto &feat : sparse_buf_) {
      q_sa += weights_[row_offset + feat.index] * feat.value;
      touch_trace(row_offset + feat.index, feat.value);
    }
  } else {
    extractor_->extract_dense(state, dense_buf_);
    for (usize f = 0; f < nf; ++f) {
      const Scalar val = dense_buf_[f];
      if (val != 0.0) {
        q_sa += weights_[row_offset + f] * val;
        touch_trace(row_offset + f, val);
      }
    }
  }

  Scalar target = reward;
  if (!flags.terminated) {
    if (next_action < 0 || next_action >= num_actions_) {
      throw std::out_of_range(
          "next_action out of range for non-terminal transition");
    }
    target += gamma_ * q_value(next_state, next_action);
  }

  const Scalar td_error = target - q_sa;
  const Scalar step_scale = alpha_ * td_error;

  for (usize idx : active_indices_) {
    weights_[idx] += step_scale * traces_[idx];
  }

  if (flags.done()) {
    reset_traces();
  } else {
    decay_and_prune_traces(gamma_ * lambda_);
  }

  return std::abs(td_error);
}

void SemiGradientSarsaLambdaAgent::fit(env::ContinuousEnvironment &env,
                                       i64 episodes,
                                       i64 max_steps_per_episode) {
  if (env.state_dim() != state_dim() || env.num_actions() != num_actions_) {
    throw std::invalid_argument(
        "Environment dimensions do not match SemiGradientSarsaLambdaAgent");
  }
  if (episodes <= 0 || max_steps_per_episode <= 0) {
    throw std::invalid_argument(
        "episodes and max_steps_per_episode must be > 0");
  }

  const i64 base_ep = static_cast<i64>(history_.episode_returns.size());
  history_.episode_returns.reserve(history_.episode_returns.size() +
                                   static_cast<usize>(episodes));
  history_.episode_lengths.reserve(history_.episode_lengths.size() +
                                   static_cast<usize>(episodes));
  history_.epsilons.reserve(history_.epsilons.size() +
                            static_cast<usize>(episodes));
  history_.mean_td_errors.reserve(history_.mean_td_errors.size() +
                                  static_cast<usize>(episodes));

  for (i64 ep = 0; ep < episodes; ++ep) {
    sync_policy_episode(base_ep + ep);
    reset_traces();

    const auto init_span = env.reset();
    std::vector<Scalar> s(init_span.begin(), init_span.end());
    ActionId a = select_action(s);

    Scalar total_return = 0.0;
    Scalar td_sum = 0.0;
    i64 steps = 0;

    for (i64 t = 0; t < max_steps_per_episode; ++t) {
      auto outcome = env.step(a);
      total_return += outcome.reward;
      ++steps;

      if (!outcome.done() && t + 1 == max_steps_per_episode) {
        outcome.flags.truncated = true;
      }

      const ActionId a_next = outcome.flags.terminated
                                  ? 0
                                  : select_action(outcome.next_observation);
      td_sum += update_step(s, a, outcome.reward, outcome.next_observation,
                            a_next, outcome.flags);

      if (outcome.done()) {
        break;
      }
      s = std::move(outcome.next_observation);
      a = a_next;
    }

    history_.episode_returns.push_back(total_return);
    history_.episode_lengths.push_back(steps);
    history_.epsilons.push_back(current_epsilon_);
    history_.mean_td_errors.push_back(
        steps > 0 ? td_sum / static_cast<Scalar>(steps) : 0.0);
  }
}

LinearStateExplanation SemiGradientSarsaLambdaAgent::explain_state(
    std::span<const Scalar> state) const {
  const auto q = q_values(state);
  const auto probs = policy_->action_probs(q);
  const ActionId greedy_a = greedy_action(state);
  const Scalar v_s = q[static_cast<usize>(greedy_a)];

  Scalar entropy = 0.0;
  for (Scalar p : probs) {
    if (p > 1e-12) {
      entropy -= p * std::log(p);
    }
  }

  std::vector<Scalar> phi(static_cast<usize>(num_features_), 0.0);
  extractor_->extract_dense(state, phi);
  Scalar norm_sq = 0.0;
  i64 active_cnt = 0;
  for (Scalar val : phi) {
    if (std::abs(val) > 1e-12) {
      ++active_cnt;
      norm_sq += val * val;
    }
  }

  std::vector<LinearActionExplanation> actions;
  actions.reserve(static_cast<usize>(num_actions_));
  for (i64 a = 0; a < num_actions_; ++a) {
    const usize idx = static_cast<usize>(a);
    actions.push_back(LinearActionExplanation{
        .action = a,
        .q_value = q[idx],
        .advantage = q[idx] - v_s,
        .policy_prob = probs[idx],
        .is_greedy = (a == greedy_a),
    });
  }

  std::ostringstream oss;
  oss << "Linear FA (" << extractor_->name() << ", D=" << num_features_
      << ", active=" << active_cnt << "): V(s)=" << v_s
      << ", greedy_action=" << greedy_a << ", entropy=" << entropy;

  return LinearStateExplanation{
      .state = std::vector<Scalar>(state.begin(), state.end()),
      .state_value = v_s,
      .greedy_action = greedy_a,
      .policy_entropy = entropy,
      .feature_l2_norm = std::sqrt(norm_sq),
      .active_feature_count = active_cnt,
      .actions = std::move(actions),
      .summary = oss.str(),
  };
}

} // namespace phala::agents
