// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 V SS Karthik

#include "phala/agents/trace_agents.hpp"

#include <algorithm>
#include <cmath>
#include <sstream>
#include <stdexcept>
#include <utility>

#include "phala/core/validation.hpp"

namespace phala::agents {

namespace {

constexpr Scalar kTracePruneThreshold = 1e-8;

void validate_trace_hyperparams(Scalar alpha, Scalar lambda) {
  core::check_finite(alpha, "learning_rate");
  if (alpha <= 0.0 || alpha > 1.0) {
    throw std::invalid_argument("learning_rate must be in (0, 1]");
  }
  core::check_probability(lambda, "lambda");
}

void validate_trace_fit_args(i64 episodes, i64 max_steps_per_episode) {
  if (episodes <= 0) {
    throw std::invalid_argument("episodes must be positive");
  }
  if (max_steps_per_episode <= 0) {
    throw std::invalid_argument("max_steps_per_episode must be positive");
  }
}

} // namespace

// --- 1. SarsaLambdaAgent ---

SarsaLambdaAgent::SarsaLambdaAgent(i64 num_states, i64 num_actions,
                                   Scalar learning_rate, Scalar discount_factor,
                                   Scalar lambda, TraceMode trace_mode,
                                   EpsilonSchedule schedule, Seed seed,
                                   std::shared_ptr<policies::Policy> policy)
    : BaseTabularAgent(num_states, num_actions, discount_factor, schedule, seed,
                       std::move(policy)),
      alpha_(learning_rate), lambda_(lambda), trace_mode_(trace_mode) {
  validate_trace_hyperparams(alpha_, lambda_);
  const usize total = static_cast<usize>(num_states_ * num_actions_);
  traces_.assign(total, 0.0);
  in_active_.assign(total, 0);
  active_indices_.reserve(total);
}

void SarsaLambdaAgent::reset_traces() noexcept {
  for (const usize idx : active_indices_) {
    traces_[idx] = 0.0;
    in_active_[idx] = 0;
  }
  active_indices_.clear();
}

void SarsaLambdaAgent::reset_parameters() {
  BaseTabularAgent::reset_parameters();
  reset_traces();
}

void SarsaLambdaAgent::touch_trace(usize idx) {
  if (trace_mode_ == TraceMode::Replacing) {
    traces_[idx] = 1.0;
  } else {
    traces_[idx] += 1.0;
  }
  if (in_active_[idx] == 0) {
    in_active_[idx] = 1;
    active_indices_.push_back(idx);
  }
}

void SarsaLambdaAgent::decay_and_prune_traces(Scalar factor) {
  if (factor <= 0.0) {
    reset_traces();
    return;
  }
  usize write_pos = 0;
  for (usize read_pos = 0; read_pos < active_indices_.size(); ++read_pos) {
    const usize idx = active_indices_[read_pos];
    const Scalar decayed = traces_[idx] * factor;
    if (decayed >= kTracePruneThreshold) {
      traces_[idx] = decayed;
      active_indices_[write_pos++] = idx;
    } else {
      traces_[idx] = 0.0;
      in_active_[idx] = 0;
    }
  }
  active_indices_.resize(write_pos);
}

Scalar SarsaLambdaAgent::update_step(StateId s, ActionId a, Scalar reward,
                                     StateId s_next, ActionId a_next,
                                     StepFlags flags) {
  core::check_finite(reward, "reward");
  const usize idx = flat_index(s, a);
  const usize next_idx = flat_index(s_next, a_next);

  const Scalar bootstrap = flags.terminated ? 0.0 : q_table_[next_idx];
  const Scalar target = reward + gamma_ * bootstrap;
  const Scalar td_error = target - q_table_[idx];

  touch_trace(idx);
  ++visits_[idx];

  const Scalar step_scale = alpha_ * td_error;
  for (const usize active_idx : active_indices_) {
    q_table_[active_idx] += step_scale * traces_[active_idx];
  }

  if (flags.done()) {
    reset_traces();
  } else {
    decay_and_prune_traces(gamma_ * lambda_);
  }

  return std::abs(td_error);
}

void SarsaLambdaAgent::fit(env::DiscreteEnvironment &env, i64 episodes,
                           i64 max_steps_per_episode) {
  validate_env_dimensions(env);
  validate_trace_fit_args(episodes, max_steps_per_episode);

  history_.reserve(history_.episode_returns.size() +
                   static_cast<usize>(episodes));

  for (i64 ep = 0; ep < episodes; ++ep) {
    const i64 global_ep = static_cast<i64>(history_.episode_returns.size());
    sync_policy_episode(global_ep);
    reset_traces();

    StateId s = env.reset();
    ActionId a = select_policy_action(s);
    Scalar ep_return = 0.0;
    Scalar td_sum = 0.0;
    i64 steps = 0;

    for (i64 step = 0; step < max_steps_per_episode; ++step) {
      const auto out = env.step(a);
      const bool hit_horizon =
          (step + 1 >= max_steps_per_episode) && !out.flags.terminated;
      StepFlags flags = out.flags;
      if (hit_horizon) {
        flags.truncated = true;
      }

      const ActionId a_next = select_policy_action(out.next_state);
      td_sum += update_step(s, a, out.reward, out.next_state, a_next, flags);

      ep_return += out.reward;
      ++steps;
      s = out.next_state;
      a = a_next;

      if (flags.done()) {
        break;
      }
    }

    history_.episode_returns.push_back(ep_return);
    history_.episode_lengths.push_back(steps);
    history_.epsilons.push_back(current_epsilon_);
    history_.mean_td_errors.push_back(
        steps > 0 ? (td_sum / static_cast<Scalar>(steps)) : 0.0);
  }
}

TabularStateExplanation SarsaLambdaAgent::explain_state(StateId state) const {
  auto exp = BaseTabularAgent::explain_state(state);
  const usize row = static_cast<usize>(state * num_actions_);
  Scalar max_trace = 0.0;
  for (ActionId a = 0; a < num_actions_; ++a) {
    max_trace = std::max(max_trace, traces_[row + static_cast<usize>(a)]);
  }
  std::ostringstream oss;
  oss << exp.summary << " SARSA(lambda=" << lambda_
      << ", max_trace=" << max_trace
      << ", active_traces=" << active_indices_.size() << ").";
  exp.summary = oss.str();
  return exp;
}

// --- 2. WatkinsQLambdaAgent ---

WatkinsQLambdaAgent::WatkinsQLambdaAgent(
    i64 num_states, i64 num_actions, Scalar learning_rate,
    Scalar discount_factor, Scalar lambda, TraceMode trace_mode,
    EpsilonSchedule schedule, Seed seed,
    std::shared_ptr<policies::Policy> policy)
    : BaseTabularAgent(num_states, num_actions, discount_factor, schedule, seed,
                       std::move(policy)),
      alpha_(learning_rate), lambda_(lambda), trace_mode_(trace_mode) {
  validate_trace_hyperparams(alpha_, lambda_);
  const usize total = static_cast<usize>(num_states_ * num_actions_);
  traces_.assign(total, 0.0);
  in_active_.assign(total, 0);
  active_indices_.reserve(total);
}

void WatkinsQLambdaAgent::reset_traces() noexcept {
  for (const usize idx : active_indices_) {
    traces_[idx] = 0.0;
    in_active_[idx] = 0;
  }
  active_indices_.clear();
}

void WatkinsQLambdaAgent::reset_parameters() {
  BaseTabularAgent::reset_parameters();
  reset_traces();
}

void WatkinsQLambdaAgent::touch_trace(usize idx) {
  if (trace_mode_ == TraceMode::Replacing) {
    traces_[idx] = 1.0;
  } else {
    traces_[idx] += 1.0;
  }
  if (in_active_[idx] == 0) {
    in_active_[idx] = 1;
    active_indices_.push_back(idx);
  }
}

void WatkinsQLambdaAgent::decay_and_prune_traces(Scalar factor) {
  if (factor <= 0.0) {
    reset_traces();
    return;
  }
  usize write_pos = 0;
  for (usize read_pos = 0; read_pos < active_indices_.size(); ++read_pos) {
    const usize idx = active_indices_[read_pos];
    const Scalar decayed = traces_[idx] * factor;
    if (decayed >= kTracePruneThreshold) {
      traces_[idx] = decayed;
      active_indices_[write_pos++] = idx;
    } else {
      traces_[idx] = 0.0;
      in_active_[idx] = 0;
    }
  }
  active_indices_.resize(write_pos);
}

Scalar WatkinsQLambdaAgent::update_step(StateId s, ActionId a, Scalar reward,
                                        StateId s_next, ActionId a_next,
                                        StepFlags flags) {
  core::check_finite(reward, "reward");
  const usize idx = flat_index(s, a);
  const usize next_idx = flat_index(s_next, a_next);

  const Scalar best_next_q = max_q(s_next);
  const Scalar bootstrap = flags.terminated ? 0.0 : best_next_q;
  const Scalar target = reward + gamma_ * bootstrap;
  const Scalar td_error = target - q_table_[idx];

  touch_trace(idx);
  ++visits_[idx];

  const Scalar step_scale = alpha_ * td_error;
  for (const usize active_idx : active_indices_) {
    q_table_[active_idx] += step_scale * traces_[active_idx];
  }

  // Re-evaluate greedy optimality at s_next after Q-table update
  const Scalar updated_best_next_q = max_q(s_next);
  const bool next_action_is_greedy =
      (q_table_[next_idx] >= updated_best_next_q - 1e-12);

  if (flags.done() || !next_action_is_greedy) {
    reset_traces();
  } else {
    decay_and_prune_traces(gamma_ * lambda_);
  }

  return std::abs(td_error);
}

void WatkinsQLambdaAgent::fit(env::DiscreteEnvironment &env, i64 episodes,
                              i64 max_steps_per_episode) {
  validate_env_dimensions(env);
  validate_trace_fit_args(episodes, max_steps_per_episode);

  history_.reserve(history_.episode_returns.size() +
                   static_cast<usize>(episodes));

  for (i64 ep = 0; ep < episodes; ++ep) {
    const i64 global_ep = static_cast<i64>(history_.episode_returns.size());
    sync_policy_episode(global_ep);
    reset_traces();

    StateId s = env.reset();
    ActionId a = select_policy_action(s);
    Scalar ep_return = 0.0;
    Scalar td_sum = 0.0;
    i64 steps = 0;

    for (i64 step = 0; step < max_steps_per_episode; ++step) {
      const auto out = env.step(a);
      const bool hit_horizon =
          (step + 1 >= max_steps_per_episode) && !out.flags.terminated;
      StepFlags flags = out.flags;
      if (hit_horizon) {
        flags.truncated = true;
      }

      const ActionId a_next = select_policy_action(out.next_state);
      td_sum += update_step(s, a, out.reward, out.next_state, a_next, flags);

      ep_return += out.reward;
      ++steps;
      s = out.next_state;
      a = a_next;

      if (flags.done()) {
        break;
      }
    }

    history_.episode_returns.push_back(ep_return);
    history_.episode_lengths.push_back(steps);
    history_.epsilons.push_back(current_epsilon_);
    history_.mean_td_errors.push_back(
        steps > 0 ? (td_sum / static_cast<Scalar>(steps)) : 0.0);
  }
}

TabularStateExplanation
WatkinsQLambdaAgent::explain_state(StateId state) const {
  auto exp = BaseTabularAgent::explain_state(state);
  const usize row = static_cast<usize>(state * num_actions_);
  Scalar max_trace = 0.0;
  for (ActionId a = 0; a < num_actions_; ++a) {
    max_trace = std::max(max_trace, traces_[row + static_cast<usize>(a)]);
  }
  std::ostringstream oss;
  oss << exp.summary << " WatkinsQ(lambda=" << lambda_
      << ", max_trace=" << max_trace
      << ", active_traces=" << active_indices_.size() << ").";
  exp.summary = oss.str();
  return exp;
}

} // namespace phala::agents
