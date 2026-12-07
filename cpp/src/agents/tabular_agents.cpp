// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 V SS Karthik

#include "phala/agents/tabular_agents.hpp"

#include <algorithm>
#include <cmath>
#include <limits>
#include <sstream>
#include <stdexcept>

#include "phala/core/validation.hpp"

namespace phala::agents {

namespace {

void validate_learning_rate(Scalar alpha) {
  core::check_finite(alpha, "learning_rate");
  if (alpha <= 0.0 || alpha > 1.0) {
    throw std::invalid_argument("learning_rate must be in (0, 1]");
  }
}

void validate_fit_args(i64 episodes, i64 max_steps_per_episode) {
  if (episodes <= 0) {
    throw std::invalid_argument("episodes must be positive");
  }
  if (max_steps_per_episode <= 0) {
    throw std::invalid_argument("max_steps_per_episode must be positive");
  }
}

} // namespace

// --- BaseTabularAgent ---

BaseTabularAgent::BaseTabularAgent(i64 num_states, i64 num_actions,
                                   Scalar discount_factor,
                                   EpsilonSchedule schedule, Seed seed)
    : num_states_(num_states), num_actions_(num_actions),
      gamma_(discount_factor), schedule_(schedule),
      current_epsilon_(schedule.initial_epsilon), rng_(seed) {
  if (num_states_ <= 0) {
    throw std::invalid_argument("num_states must be positive");
  }
  if (num_actions_ <= 0) {
    throw std::invalid_argument("num_actions must be positive");
  }
  core::check_discount_factor(gamma_);
  schedule_.validate();

  const usize total = static_cast<usize>(num_states_ * num_actions_);
  q_table_.assign(total, 0.0);
  visits_.assign(total, 0);
}

void BaseTabularAgent::seed(Seed new_seed) { rng_.seed(new_seed); }

void BaseTabularAgent::reset_parameters() {
  std::fill(q_table_.begin(), q_table_.end(), 0.0);
  std::fill(visits_.begin(), visits_.end(), 0);
  current_epsilon_ = schedule_.initial_epsilon;
  history_.clear();
}

usize BaseTabularAgent::flat_index(StateId s, ActionId a) const {
  core::check_index_bounds(s, num_states_, "state");
  core::check_index_bounds(a, num_actions_, "action");
  return static_cast<usize>(s * num_actions_ + a);
}

void BaseTabularAgent::validate_env_dimensions(
    const env::DiscreteEnvironment &env) const {
  if (env.num_states() != num_states_ || env.num_actions() != num_actions_) {
    throw std::invalid_argument(
        "Environment dimensions do not match agent (num_states, num_actions)");
  }
}

ActionId BaseTabularAgent::greedy_action(StateId state) const {
  core::check_index_bounds(state, num_states_, "state");
  const usize row = static_cast<usize>(state * num_actions_);
  Scalar best_q = -std::numeric_limits<Scalar>::infinity();
  ActionId best_a = 0;
  for (ActionId a = 0; a < num_actions_; ++a) {
    const Scalar q = q_table_[row + static_cast<usize>(a)];
    if (q > best_q + 1e-12) {
      best_q = q;
      best_a = a;
    }
  }
  return best_a;
}

ActionId BaseTabularAgent::select_action(StateId state, Scalar epsilon) {
  core::check_index_bounds(state, num_states_, "state");
  if (epsilon > 0.0 && rng_.bernoulli(epsilon)) {
    return rng_.uniform_int(0, num_actions_ - 1);
  }
  return greedy_action(state);
}

ActionId BaseTabularAgent::predict(StateId state, bool deterministic) {
  if (deterministic) {
    return greedy_action(state);
  }
  return select_action(state, current_epsilon_);
}

Scalar BaseTabularAgent::max_q(StateId s) const {
  const usize row = static_cast<usize>(s * num_actions_);
  Scalar best_q = -std::numeric_limits<Scalar>::infinity();
  for (ActionId a = 0; a < num_actions_; ++a) {
    best_q = std::max(best_q, q_table_[row + static_cast<usize>(a)]);
  }
  return best_q;
}

Scalar BaseTabularAgent::expected_q(StateId s, Scalar epsilon) const {
  const usize row = static_cast<usize>(s * num_actions_);
  const ActionId best_a = greedy_action(s);
  const Scalar explore_prob = epsilon / static_cast<Scalar>(num_actions_);
  const Scalar greedy_prob = (1.0 - epsilon) + explore_prob;

  Scalar total = 0.0;
  for (ActionId a = 0; a < num_actions_; ++a) {
    const Scalar pi_a = (a == best_a) ? greedy_prob : explore_prob;
    total += pi_a * q_table_[row + static_cast<usize>(a)];
  }
  return total;
}

TabularStateExplanation BaseTabularAgent::explain_state(StateId state) const {
  core::check_index_bounds(state, num_states_, "state");

  const usize row = static_cast<usize>(state * num_actions_);
  const ActionId best_a = greedy_action(state);
  const Scalar best_q = q_table_[row + static_cast<usize>(best_a)];
  const Scalar explore_prob =
      current_epsilon_ / static_cast<Scalar>(num_actions_);
  const Scalar greedy_prob = (1.0 - current_epsilon_) + explore_prob;

  TabularStateExplanation exp;
  exp.state = state;
  exp.state_value = best_q;
  exp.greedy_action = best_a;
  exp.actions.reserve(static_cast<usize>(num_actions_));

  i64 total_visits = 0;
  Scalar entropy = 0.0;

  for (ActionId a = 0; a < num_actions_; ++a) {
    const usize idx = row + static_cast<usize>(a);
    const Scalar q = q_table_[idx];
    const i64 n_sa = visits_[idx];
    total_visits += n_sa;

    const Scalar pi_a = (a == best_a) ? greedy_prob : explore_prob;
    if (pi_a > 1e-15) {
      entropy -= pi_a * std::log(pi_a);
    }

    exp.actions.push_back(TabularActionInfo{
        .action = a,
        .q_value = q,
        .q_value_b = q,
        .advantage = q - best_q,
        .visit_count = n_sa,
        .policy_prob = pi_a,
        .is_greedy = (a == best_a),
    });
  }

  exp.total_visits = total_visits;
  exp.uncertainty_score =
      1.0 / std::sqrt(static_cast<Scalar>(total_visits) + 1.0);
  exp.policy_entropy = std::max<Scalar>(0.0, entropy);

  std::ostringstream oss;
  oss << "State " << state << " (visits=" << total_visits
      << ", uncertainty=" << exp.uncertainty_score
      << "): greedy action=" << best_a << " with Q=" << best_q
      << " (eps=" << current_epsilon_ << ").";
  exp.summary = oss.str();

  return exp;
}

// --- 1. MonteCarloAgent ---

MonteCarloAgent::MonteCarloAgent(i64 num_states, i64 num_actions,
                                 Scalar discount_factor, bool first_visit,
                                 Scalar step_size, EpsilonSchedule schedule,
                                 Seed seed)
    : BaseTabularAgent(num_states, num_actions, discount_factor, schedule,
                       seed),
      first_visit_(first_visit), alpha_(step_size),
      return_counts_(static_cast<usize>(num_states * num_actions), 0) {
  if (alpha_ >= 0.0) {
    validate_learning_rate(alpha_);
  }
}

void MonteCarloAgent::reset_parameters() {
  BaseTabularAgent::reset_parameters();
  std::fill(return_counts_.begin(), return_counts_.end(), 0);
}

Scalar MonteCarloAgent::update_episode(
    std::span<const DiscreteTransition> trajectory) {
  if (trajectory.empty()) {
    return 0.0;
  }

  const usize T = trajectory.size();
  std::vector<Scalar> returns(T, 0.0);
  Scalar g = 0.0;
  for (usize t = T; t-- > 0;) {
    g = trajectory[t].reward + gamma_ * g;
    returns[t] = g;
  }

  std::vector<u8> visited_mask;
  if (first_visit_) {
    visited_mask.assign(q_table_.size(), 0);
  }

  Scalar abs_error_sum = 0.0;
  i64 updates = 0;

  for (usize t = 0; t < T; ++t) {
    const auto &tr = trajectory[t];
    const usize idx = flat_index(tr.state, tr.action);
    ++visits_[idx];

    if (first_visit_) {
      if (visited_mask[idx] != 0) {
        continue;
      }
      visited_mask[idx] = 1;
    }

    ++return_counts_[idx];
    const Scalar lr = (alpha_ > 0.0)
                          ? alpha_
                          : (1.0 / static_cast<Scalar>(return_counts_[idx]));
    const Scalar td_err = returns[t] - q_table_[idx];
    q_table_[idx] += lr * td_err;
    abs_error_sum += std::abs(td_err);
    ++updates;
  }

  return updates > 0 ? (abs_error_sum / static_cast<Scalar>(updates)) : 0.0;
}

void MonteCarloAgent::fit(env::DiscreteEnvironment &env, i64 episodes,
                          i64 max_steps_per_episode) {
  validate_env_dimensions(env);
  validate_fit_args(episodes, max_steps_per_episode);

  history_.reserve(history_.episode_returns.size() +
                   static_cast<usize>(episodes));
  std::vector<DiscreteTransition> trajectory;
  trajectory.reserve(static_cast<usize>(max_steps_per_episode));

  for (i64 ep = 0; ep < episodes; ++ep) {
    const i64 global_ep = static_cast<i64>(history_.episode_returns.size());
    current_epsilon_ = schedule_.value_at(global_ep);

    trajectory.clear();
    StateId s = env.reset();
    Scalar ep_return = 0.0;

    for (i64 step = 0; step < max_steps_per_episode; ++step) {
      const ActionId a = select_action(s, current_epsilon_);
      const auto out = env.step(a);
      trajectory.push_back(DiscreteTransition{
          .state = s,
          .action = a,
          .reward = out.reward,
          .next_state = out.next_state,
          .flags = out.flags,
      });
      ep_return += out.reward;
      s = out.next_state;
      if (out.done()) {
        break;
      }
    }

    const Scalar mean_err = update_episode(trajectory);
    history_.episode_returns.push_back(ep_return);
    history_.episode_lengths.push_back(static_cast<i64>(trajectory.size()));
    history_.epsilons.push_back(current_epsilon_);
    history_.mean_td_errors.push_back(mean_err);
  }
}

// --- 2. SarsaAgent ---

SarsaAgent::SarsaAgent(i64 num_states, i64 num_actions, Scalar learning_rate,
                       Scalar discount_factor, EpsilonSchedule schedule,
                       Seed seed)
    : BaseTabularAgent(num_states, num_actions, discount_factor, schedule,
                       seed),
      alpha_(learning_rate) {
  validate_learning_rate(alpha_);
}

Scalar SarsaAgent::update_step(StateId s, ActionId a, Scalar reward,
                               StateId s_next, ActionId a_next,
                               StepFlags flags) {
  core::check_finite(reward, "reward");
  const usize idx = flat_index(s, a);
  const usize next_idx = flat_index(s_next, a_next);

  const Scalar bootstrap = flags.terminated ? 0.0 : q_table_[next_idx];
  const Scalar target = reward + gamma_ * bootstrap;
  const Scalar td_error = target - q_table_[idx];

  q_table_[idx] += alpha_ * td_error;
  ++visits_[idx];
  return std::abs(td_error);
}

void SarsaAgent::fit(env::DiscreteEnvironment &env, i64 episodes,
                     i64 max_steps_per_episode) {
  validate_env_dimensions(env);
  validate_fit_args(episodes, max_steps_per_episode);

  history_.reserve(history_.episode_returns.size() +
                   static_cast<usize>(episodes));

  for (i64 ep = 0; ep < episodes; ++ep) {
    const i64 global_ep = static_cast<i64>(history_.episode_returns.size());
    current_epsilon_ = schedule_.value_at(global_ep);

    StateId s = env.reset();
    ActionId a = select_action(s, current_epsilon_);
    Scalar ep_return = 0.0;
    Scalar td_sum = 0.0;
    i64 steps = 0;

    for (i64 step = 0; step < max_steps_per_episode; ++step) {
      const auto out = env.step(a);
      const ActionId a_next = select_action(out.next_state, current_epsilon_);
      td_sum +=
          update_step(s, a, out.reward, out.next_state, a_next, out.flags);

      ep_return += out.reward;
      ++steps;
      s = out.next_state;
      a = a_next;

      if (out.done()) {
        break;
      }
    }

    history_.episode_returns.push_back(ep_return);
    history_.episode_lengths.push_back(steps);
    history_.epsilons.push_back(current_epsilon_);
    history_.mean_td_errors.push_back(
        steps > 0 ? td_sum / static_cast<Scalar>(steps) : 0.0);
  }
}

// --- 3. QLearningAgent ---

QLearningAgent::QLearningAgent(i64 num_states, i64 num_actions,
                               Scalar learning_rate, Scalar discount_factor,
                               EpsilonSchedule schedule, Seed seed)
    : BaseTabularAgent(num_states, num_actions, discount_factor, schedule,
                       seed),
      alpha_(learning_rate) {
  validate_learning_rate(alpha_);
}

Scalar QLearningAgent::update_step(StateId s, ActionId a, Scalar reward,
                                   StateId s_next, StepFlags flags) {
  core::check_finite(reward, "reward");
  core::check_index_bounds(s_next, num_states_, "next_state");
  const usize idx = flat_index(s, a);

  const Scalar bootstrap = flags.terminated ? 0.0 : max_q(s_next);
  const Scalar target = reward + gamma_ * bootstrap;
  const Scalar td_error = target - q_table_[idx];

  q_table_[idx] += alpha_ * td_error;
  ++visits_[idx];
  return std::abs(td_error);
}

void QLearningAgent::fit(env::DiscreteEnvironment &env, i64 episodes,
                         i64 max_steps_per_episode) {
  validate_env_dimensions(env);
  validate_fit_args(episodes, max_steps_per_episode);

  history_.reserve(history_.episode_returns.size() +
                   static_cast<usize>(episodes));

  for (i64 ep = 0; ep < episodes; ++ep) {
    const i64 global_ep = static_cast<i64>(history_.episode_returns.size());
    current_epsilon_ = schedule_.value_at(global_ep);

    StateId s = env.reset();
    Scalar ep_return = 0.0;
    Scalar td_sum = 0.0;
    i64 steps = 0;

    for (i64 step = 0; step < max_steps_per_episode; ++step) {
      const ActionId a = select_action(s, current_epsilon_);
      const auto out = env.step(a);
      td_sum += update_step(s, a, out.reward, out.next_state, out.flags);

      ep_return += out.reward;
      ++steps;
      s = out.next_state;

      if (out.done()) {
        break;
      }
    }

    history_.episode_returns.push_back(ep_return);
    history_.episode_lengths.push_back(steps);
    history_.epsilons.push_back(current_epsilon_);
    history_.mean_td_errors.push_back(
        steps > 0 ? td_sum / static_cast<Scalar>(steps) : 0.0);
  }
}

// --- 4. ExpectedSarsaAgent ---

ExpectedSarsaAgent::ExpectedSarsaAgent(i64 num_states, i64 num_actions,
                                       Scalar learning_rate,
                                       Scalar discount_factor,
                                       EpsilonSchedule schedule, Seed seed)
    : BaseTabularAgent(num_states, num_actions, discount_factor, schedule,
                       seed),
      alpha_(learning_rate) {
  validate_learning_rate(alpha_);
}

Scalar ExpectedSarsaAgent::update_step(StateId s, ActionId a, Scalar reward,
                                       StateId s_next, StepFlags flags,
                                       Scalar policy_epsilon) {
  core::check_finite(reward, "reward");
  core::check_probability(policy_epsilon, "policy_epsilon");
  core::check_index_bounds(s_next, num_states_, "next_state");
  const usize idx = flat_index(s, a);

  const Scalar bootstrap =
      flags.terminated ? 0.0 : expected_q(s_next, policy_epsilon);
  const Scalar target = reward + gamma_ * bootstrap;
  const Scalar td_error = target - q_table_[idx];

  q_table_[idx] += alpha_ * td_error;
  ++visits_[idx];
  return std::abs(td_error);
}

void ExpectedSarsaAgent::fit(env::DiscreteEnvironment &env, i64 episodes,
                             i64 max_steps_per_episode) {
  validate_env_dimensions(env);
  validate_fit_args(episodes, max_steps_per_episode);

  history_.reserve(history_.episode_returns.size() +
                   static_cast<usize>(episodes));

  for (i64 ep = 0; ep < episodes; ++ep) {
    const i64 global_ep = static_cast<i64>(history_.episode_returns.size());
    current_epsilon_ = schedule_.value_at(global_ep);

    StateId s = env.reset();
    Scalar ep_return = 0.0;
    Scalar td_sum = 0.0;
    i64 steps = 0;

    for (i64 step = 0; step < max_steps_per_episode; ++step) {
      const ActionId a = select_action(s, current_epsilon_);
      const auto out = env.step(a);
      td_sum += update_step(s, a, out.reward, out.next_state, out.flags,
                            current_epsilon_);

      ep_return += out.reward;
      ++steps;
      s = out.next_state;

      if (out.done()) {
        break;
      }
    }

    history_.episode_returns.push_back(ep_return);
    history_.episode_lengths.push_back(steps);
    history_.epsilons.push_back(current_epsilon_);
    history_.mean_td_errors.push_back(
        steps > 0 ? td_sum / static_cast<Scalar>(steps) : 0.0);
  }
}

// --- 5. DoubleQLearningAgent ---

DoubleQLearningAgent::DoubleQLearningAgent(i64 num_states, i64 num_actions,
                                           Scalar learning_rate,
                                           Scalar discount_factor,
                                           EpsilonSchedule schedule, Seed seed)
    : BaseTabularAgent(num_states, num_actions, discount_factor, schedule,
                       seed),
      alpha_(learning_rate),
      q_a_(static_cast<usize>(num_states * num_actions), 0.0),
      q_b_(static_cast<usize>(num_states * num_actions), 0.0) {
  validate_learning_rate(alpha_);
}

void DoubleQLearningAgent::reset_parameters() {
  BaseTabularAgent::reset_parameters();
  std::fill(q_a_.begin(), q_a_.end(), 0.0);
  std::fill(q_b_.begin(), q_b_.end(), 0.0);
}

Scalar DoubleQLearningAgent::update_step(StateId s, ActionId a, Scalar reward,
                                         StateId s_next, StepFlags flags) {
  core::check_finite(reward, "reward");
  core::check_index_bounds(s_next, num_states_, "next_state");
  const usize idx = flat_index(s, a);
  const usize next_row = static_cast<usize>(s_next * num_actions_);

  Scalar td_error = 0.0;
  if (rng_.bernoulli(0.5)) {
    // Update Q_A using argmax from Q_A evaluated on Q_B
    Scalar bootstrap = 0.0;
    if (!flags.terminated) {
      ActionId best_a = 0;
      Scalar best_val = -std::numeric_limits<Scalar>::infinity();
      for (ActionId act = 0; act < num_actions_; ++act) {
        const Scalar v = q_a_[next_row + static_cast<usize>(act)];
        if (v > best_val + 1e-12) {
          best_val = v;
          best_a = act;
        }
      }
      bootstrap = q_b_[next_row + static_cast<usize>(best_a)];
    }
    td_error = (reward + gamma_ * bootstrap) - q_a_[idx];
    q_a_[idx] += alpha_ * td_error;
  } else {
    // Update Q_B using argmax from Q_B evaluated on Q_A
    Scalar bootstrap = 0.0;
    if (!flags.terminated) {
      ActionId best_b = 0;
      Scalar best_val = -std::numeric_limits<Scalar>::infinity();
      for (ActionId act = 0; act < num_actions_; ++act) {
        const Scalar v = q_b_[next_row + static_cast<usize>(act)];
        if (v > best_val + 1e-12) {
          best_val = v;
          best_b = act;
        }
      }
      bootstrap = q_a_[next_row + static_cast<usize>(best_b)];
    }
    td_error = (reward + gamma_ * bootstrap) - q_b_[idx];
    q_b_[idx] += alpha_ * td_error;
  }

  // Keep combined q_table_ synchronized as 0.5 * (Q_A + Q_B)
  q_table_[idx] = 0.5 * (q_a_[idx] + q_b_[idx]);
  ++visits_[idx];
  return std::abs(td_error);
}

void DoubleQLearningAgent::fit(env::DiscreteEnvironment &env, i64 episodes,
                               i64 max_steps_per_episode) {
  validate_env_dimensions(env);
  validate_fit_args(episodes, max_steps_per_episode);

  history_.reserve(history_.episode_returns.size() +
                   static_cast<usize>(episodes));

  for (i64 ep = 0; ep < episodes; ++ep) {
    const i64 global_ep = static_cast<i64>(history_.episode_returns.size());
    current_epsilon_ = schedule_.value_at(global_ep);

    StateId s = env.reset();
    Scalar ep_return = 0.0;
    Scalar td_sum = 0.0;
    i64 steps = 0;

    for (i64 step = 0; step < max_steps_per_episode; ++step) {
      const ActionId a = select_action(s, current_epsilon_);
      const auto out = env.step(a);
      td_sum += update_step(s, a, out.reward, out.next_state, out.flags);

      ep_return += out.reward;
      ++steps;
      s = out.next_state;

      if (out.done()) {
        break;
      }
    }

    history_.episode_returns.push_back(ep_return);
    history_.episode_lengths.push_back(steps);
    history_.epsilons.push_back(current_epsilon_);
    history_.mean_td_errors.push_back(
        steps > 0 ? td_sum / static_cast<Scalar>(steps) : 0.0);
  }
}

TabularStateExplanation
DoubleQLearningAgent::explain_state(StateId state) const {
  auto exp = BaseTabularAgent::explain_state(state);
  const usize row = static_cast<usize>(state * num_actions_);
  for (ActionId a = 0; a < num_actions_; ++a) {
    const usize idx = row + static_cast<usize>(a);
    exp.actions[static_cast<usize>(a)].q_value = q_a_[idx];
    exp.actions[static_cast<usize>(a)].q_value_b = q_b_[idx];
  }
  return exp;
}

} // namespace phala::agents
