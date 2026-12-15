// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 V SS Karthik

#include "phala/agents/planning_agents.hpp"

#include <algorithm>
#include <cmath>
#include <sstream>
#include <stdexcept>
#include <utility>

#include "phala/core/validation.hpp"

namespace phala::agents {

namespace {

void validate_lr(Scalar alpha) {
  core::check_finite(alpha, "learning_rate");
  if (alpha <= 0.0 || alpha > 1.0) {
    throw std::invalid_argument("learning_rate must be in (0, 1]");
  }
}

void validate_fit_params(i64 episodes, i64 max_steps_per_episode) {
  if (episodes <= 0) {
    throw std::invalid_argument("episodes must be positive");
  }
  if (max_steps_per_episode <= 0) {
    throw std::invalid_argument("max_steps_per_episode must be positive");
  }
}

} // namespace

// --- 1. NStepSarsaAgent ---

NStepSarsaAgent::NStepSarsaAgent(i64 num_states, i64 num_actions, i64 n_steps,
                                 Scalar learning_rate, Scalar discount_factor,
                                 EpsilonSchedule schedule, Seed seed,
                                 std::shared_ptr<policies::Policy> policy)
    : BaseTabularAgent(num_states, num_actions, discount_factor, schedule, seed,
                       std::move(policy)),
      n_steps_(n_steps), alpha_(learning_rate) {
  if (n_steps_ <= 0) {
    throw std::invalid_argument("n_steps must be >= 1");
  }
  validate_lr(alpha_);
}

Scalar
NStepSarsaAgent::update_episode(std::span<const DiscreteTransition> trajectory,
                                ActionId terminal_next_action) {
  if (trajectory.empty()) {
    return 0.0;
  }

  const i64 T = static_cast<i64>(trajectory.size());
  const bool final_terminated = trajectory.back().flags.terminated;
  const StateId final_next_state = trajectory.back().next_state;

  if (!final_terminated) {
    core::check_index_bounds(final_next_state, num_states_, "final_next_state");
    core::check_index_bounds(terminal_next_action, num_actions_,
                             "terminal_next_action");
  }

  Scalar td_error_sum = 0.0;
  i64 updates = 0;

  for (i64 tau = 0; tau < T; ++tau) {
    const i64 horizon_end = std::min<i64>(tau + n_steps_, T);

    Scalar g = 0.0;
    Scalar discount_pow = 1.0;
    for (i64 i = tau; i < horizon_end; ++i) {
      const auto &step_tr = trajectory[static_cast<usize>(i)];
      core::check_finite(step_tr.reward, "reward");
      g += discount_pow * step_tr.reward;
      discount_pow *= gamma_;
    }

    if (horizon_end < T) {
      const auto &boot_tr = trajectory[static_cast<usize>(horizon_end)];
      const usize boot_idx = flat_index(boot_tr.state, boot_tr.action);
      g += discount_pow * q_table_[boot_idx];
    } else if (!final_terminated) {
      const usize boot_idx = flat_index(final_next_state, terminal_next_action);
      g += discount_pow * q_table_[boot_idx];
    }

    const auto &target_tr = trajectory[static_cast<usize>(tau)];
    const usize idx = flat_index(target_tr.state, target_tr.action);
    const Scalar td_error = g - q_table_[idx];

    q_table_[idx] += alpha_ * td_error;
    ++visits_[idx];
    td_error_sum += std::abs(td_error);
    ++updates;
  }

  return updates > 0 ? (td_error_sum / static_cast<Scalar>(updates)) : 0.0;
}

void NStepSarsaAgent::fit(env::DiscreteEnvironment &env, i64 episodes,
                          i64 max_steps_per_episode) {
  validate_env_dimensions(env);
  validate_fit_params(episodes, max_steps_per_episode);

  history_.reserve(history_.episode_returns.size() +
                   static_cast<usize>(episodes));

  const usize buf_cap = static_cast<usize>(n_steps_ + 1);
  std::vector<DiscreteTransition> ring(buf_cap);

  for (i64 ep = 0; ep < episodes; ++ep) {
    const i64 global_ep = static_cast<i64>(history_.episode_returns.size());
    sync_policy_episode(global_ep);

    StateId s = env.reset();
    ActionId a = select_policy_action(s);

    ring[0].state = s;
    ring[0].action = a;

    i64 T = max_steps_per_episode;
    bool episode_ended = false;
    Scalar ep_return = 0.0;
    Scalar td_sum = 0.0;
    i64 updates = 0;

    for (i64 t = 0;; ++t) {
      if (!episode_ended) {
        const auto out = env.step(a);
        ep_return += out.reward;

        const bool hit_horizon =
            (t + 1 >= max_steps_per_episode) && !out.flags.terminated;
        StepFlags flags = out.flags;
        if (hit_horizon) {
          flags.truncated = true;
        }

        auto &cur_slot = ring[static_cast<usize>(t) % buf_cap];
        cur_slot.reward = out.reward;
        cur_slot.next_state = out.next_state;
        cur_slot.flags = flags;

        const usize next_buf_idx = static_cast<usize>(t + 1) % buf_cap;
        if (flags.done()) {
          T = t + 1;
          episode_ended = true;
          const ActionId a_end = select_policy_action(out.next_state);
          ring[next_buf_idx] = DiscreteTransition{
              .state = out.next_state,
              .action = a_end,
              .reward = 0.0,
              .next_state = out.next_state,
              .flags = flags,
          };
        } else {
          s = out.next_state;
          a = select_policy_action(s);
          ring[next_buf_idx].state = s;
          ring[next_buf_idx].action = a;
        }
      }

      const i64 tau = t - n_steps_ + 1;
      if (tau >= 0) {
        const i64 horizon_end = std::min<i64>(tau + n_steps_, T);
        Scalar g = 0.0;
        Scalar discount_pow = 1.0;

        for (i64 i = tau; i < horizon_end; ++i) {
          g += discount_pow * ring[static_cast<usize>(i) % buf_cap].reward;
          discount_pow *= gamma_;
        }

        const auto &end_slot = ring[static_cast<usize>(horizon_end) % buf_cap];
        if (horizon_end < T || !end_slot.flags.terminated) {
          const usize boot_idx = flat_index(end_slot.state, end_slot.action);
          g += discount_pow * q_table_[boot_idx];
        }

        const auto &target_slot = ring[static_cast<usize>(tau) % buf_cap];
        const usize idx = flat_index(target_slot.state, target_slot.action);
        const Scalar td_error = g - q_table_[idx];

        q_table_[idx] += alpha_ * td_error;
        ++visits_[idx];
        td_sum += std::abs(td_error);
        ++updates;
      }

      if (tau == T - 1) {
        break;
      }
    }

    history_.episode_returns.push_back(ep_return);
    history_.episode_lengths.push_back(T);
    history_.epsilons.push_back(current_epsilon_);
    history_.mean_td_errors.push_back(
        updates > 0 ? (td_sum / static_cast<Scalar>(updates)) : 0.0);
  }
}

// --- 2. DynaQAgent ---

DynaQAgent::DynaQAgent(i64 num_states, i64 num_actions, i64 planning_steps,
                       Scalar learning_rate, Scalar discount_factor,
                       EpsilonSchedule schedule, Seed seed,
                       std::shared_ptr<policies::Policy> policy)
    : BaseTabularAgent(num_states, num_actions, discount_factor, schedule, seed,
                       std::move(policy)),
      planning_steps_(planning_steps), alpha_(learning_rate) {
  if (planning_steps_ < 0) {
    throw std::invalid_argument("planning_steps must be >= 0");
  }
  validate_lr(alpha_);

  const usize total = static_cast<usize>(num_states_ * num_actions_);
  model_known_.assign(total, 0);
  model_next_state_.assign(total, core::kInvalidState);
  model_reward_.assign(total, 0.0);
  model_terminated_.assign(total, 0);
  observed_pairs_.reserve(total);
}

void DynaQAgent::reset_parameters() {
  BaseTabularAgent::reset_parameters();
  std::fill(model_known_.begin(), model_known_.end(), 0);
  std::fill(model_next_state_.begin(), model_next_state_.end(),
            core::kInvalidState);
  std::fill(model_reward_.begin(), model_reward_.end(), 0.0);
  std::fill(model_terminated_.begin(), model_terminated_.end(), 0);
  observed_pairs_.clear();
}

Scalar DynaQAgent::update_step(StateId s, ActionId a, Scalar reward,
                               StateId s_next, StepFlags flags) {
  core::check_finite(reward, "reward");
  core::check_index_bounds(s_next, num_states_, "next_state");
  const usize idx = flat_index(s, a);

  const Scalar bootstrap = flags.terminated ? 0.0 : max_q(s_next);
  const Scalar target = reward + gamma_ * bootstrap;
  const Scalar td_error = target - q_table_[idx];

  q_table_[idx] += alpha_ * td_error;
  ++visits_[idx];

  if (model_known_[idx] == 0) {
    model_known_[idx] = 1;
    observed_pairs_.emplace_back(s, a);
  }
  model_next_state_[idx] = s_next;
  model_reward_[idx] = reward;
  model_terminated_[idx] = flags.terminated ? 1 : 0;

  if (planning_steps_ > 0 && !observed_pairs_.empty()) {
    const i64 max_pair_idx = static_cast<i64>(observed_pairs_.size()) - 1;
    for (i64 k = 0; k < planning_steps_; ++k) {
      const usize rand_i =
          static_cast<usize>(rng_.uniform_int(0, max_pair_idx));
      const auto [sim_s, sim_a] = observed_pairs_[rand_i];
      const usize sim_idx = static_cast<usize>(sim_s * num_actions_ + sim_a);

      const StateId sim_next = model_next_state_[sim_idx];
      const Scalar sim_r = model_reward_[sim_idx];
      const bool sim_term = (model_terminated_[sim_idx] != 0);

      const Scalar sim_boot = sim_term ? 0.0 : max_q(sim_next);
      const Scalar sim_target = sim_r + gamma_ * sim_boot;
      q_table_[sim_idx] += alpha_ * (sim_target - q_table_[sim_idx]);
    }
  }

  return std::abs(td_error);
}

void DynaQAgent::fit(env::DiscreteEnvironment &env, i64 episodes,
                     i64 max_steps_per_episode) {
  validate_env_dimensions(env);
  validate_fit_params(episodes, max_steps_per_episode);

  history_.reserve(history_.episode_returns.size() +
                   static_cast<usize>(episodes));

  for (i64 ep = 0; ep < episodes; ++ep) {
    const i64 global_ep = static_cast<i64>(history_.episode_returns.size());
    sync_policy_episode(global_ep);

    StateId s = env.reset();
    Scalar ep_return = 0.0;
    Scalar td_sum = 0.0;
    i64 steps = 0;

    for (i64 step = 0; step < max_steps_per_episode; ++step) {
      const ActionId a = select_policy_action(s);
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
        steps > 0 ? (td_sum / static_cast<Scalar>(steps)) : 0.0);
  }
}

DynaQStateExplanation DynaQAgent::explain_dyna_state(StateId state) const {
  DynaQStateExplanation out;
  out.base = BaseTabularAgent::explain_state(state);
  out.model_predictions.reserve(static_cast<usize>(num_actions_));

  const usize row = static_cast<usize>(state * num_actions_);
  i64 known_actions = 0;

  for (ActionId a = 0; a < num_actions_; ++a) {
    const usize idx = row + static_cast<usize>(a);
    const bool known = (model_known_[idx] != 0);
    if (known) {
      ++known_actions;
    }
    out.model_predictions.push_back(LearnedTransitionInfo{
        .action = a,
        .known = known,
        .next_state = known ? model_next_state_[idx] : core::kInvalidState,
        .reward = known ? model_reward_[idx] : 0.0,
        .terminated = known ? (model_terminated_[idx] != 0) : false,
    });
  }

  std::ostringstream oss;
  oss << out.base.summary << " Learned model coverage: " << known_actions << "/"
      << num_actions_ << " actions.";
  out.base.summary = oss.str();

  return out;
}

// --- 3. PrioritizedSweepingAgent ---

PrioritizedSweepingAgent::PrioritizedSweepingAgent(
    i64 num_states, i64 num_actions, i64 planning_steps,
    Scalar priority_threshold, Scalar learning_rate, Scalar discount_factor,
    EpsilonSchedule schedule, Seed seed,
    std::shared_ptr<policies::Policy> policy)
    : BaseTabularAgent(num_states, num_actions, discount_factor, schedule, seed,
                       std::move(policy)),
      planning_steps_(planning_steps), theta_(priority_threshold),
      alpha_(learning_rate) {
  if (planning_steps_ < 0) {
    throw std::invalid_argument("planning_steps must be >= 0");
  }
  core::check_finite(theta_, "priority_threshold");
  if (theta_ < 0.0) {
    throw std::invalid_argument("priority_threshold must be >= 0");
  }
  validate_lr(alpha_);

  const usize total = static_cast<usize>(num_states_ * num_actions_);
  model_known_.assign(total, 0);
  model_next_state_.assign(total, core::kInvalidState);
  model_reward_.assign(total, 0.0);
  model_terminated_.assign(total, 0);
  latest_priority_.assign(total, 0.0);
  predecessors_.resize(static_cast<usize>(num_states_));
}

void PrioritizedSweepingAgent::reset_parameters() {
  BaseTabularAgent::reset_parameters();
  std::fill(model_known_.begin(), model_known_.end(), 0);
  std::fill(model_next_state_.begin(), model_next_state_.end(),
            core::kInvalidState);
  std::fill(model_reward_.begin(), model_reward_.end(), 0.0);
  std::fill(model_terminated_.begin(), model_terminated_.end(), 0);
  std::fill(latest_priority_.begin(), latest_priority_.end(), 0.0);
  for (auto &preds : predecessors_) {
    preds.clear();
  }
  pqueue_ = std::priority_queue<PriorityEntry>{};
  observed_pair_count_ = 0;
  next_seq_ = 0;
}

void PrioritizedSweepingAgent::push_if_above_threshold(StateId s, ActionId a,
                                                       Scalar priority) {
  if (priority <= theta_) {
    return;
  }
  const usize idx = static_cast<usize>(s * num_actions_ + a);
  if (priority > latest_priority_[idx] + 1e-12) {
    latest_priority_[idx] = priority;
    pqueue_.push(PriorityEntry{
        .priority = priority,
        .sequence = next_seq_++,
        .state = s,
        .action = a,
    });
  }
}

Scalar PrioritizedSweepingAgent::update_step(StateId s, ActionId a,
                                             Scalar reward, StateId s_next,
                                             StepFlags flags) {
  core::check_finite(reward, "reward");
  core::check_index_bounds(s_next, num_states_, "next_state");
  const usize idx = flat_index(s, a);

  // Record/update deterministic tabular model and reverse predecessor link
  if (model_known_[idx] == 0) {
    model_known_[idx] = 1;
    ++observed_pair_count_;
    predecessors_[static_cast<usize>(s_next)].emplace_back(s, a);
  } else if (model_next_state_[idx] != s_next) {
    auto &old_preds = predecessors_[static_cast<usize>(model_next_state_[idx])];
    std::erase(old_preds, std::make_pair(s, a));
    predecessors_[static_cast<usize>(s_next)].emplace_back(s, a);
  }

  model_next_state_[idx] = s_next;
  model_reward_[idx] = reward;
  model_terminated_[idx] = flags.terminated ? 1 : 0;

  const Scalar bootstrap = flags.terminated ? 0.0 : max_q(s_next);
  const Scalar direct_td = reward + gamma_ * bootstrap - q_table_[idx];
  const Scalar direct_priority = std::abs(direct_td);
  ++visits_[idx];

  push_if_above_threshold(s, a, direct_priority);

  i64 sweeps_done = 0;
  while (sweeps_done < planning_steps_ && !pqueue_.empty()) {
    const PriorityEntry top = pqueue_.top();
    pqueue_.pop();

    const usize sim_idx =
        static_cast<usize>(top.state * num_actions_ + top.action);
    // Skip stale heap entries superseded by a higher priority push
    if (top.priority + 1e-12 < latest_priority_[sim_idx]) {
      continue;
    }
    latest_priority_[sim_idx] = 0.0;

    const StateId sim_next = model_next_state_[sim_idx];
    const Scalar sim_r = model_reward_[sim_idx];
    const bool sim_term = (model_terminated_[sim_idx] != 0);

    const Scalar sim_boot = sim_term ? 0.0 : max_q(sim_next);
    const Scalar sim_td = (sim_r + gamma_ * sim_boot) - q_table_[sim_idx];
    q_table_[sim_idx] += alpha_ * sim_td;
    ++sweeps_done;

    // Backpropagate Bellman error priority to all known predecessors of
    // top.state
    const Scalar new_v_sim = max_q(top.state);
    for (const auto &[pred_s, pred_a] :
         predecessors_[static_cast<usize>(top.state)]) {
      const usize pred_idx = static_cast<usize>(pred_s * num_actions_ + pred_a);
      const Scalar pred_r = model_reward_[pred_idx];
      const bool pred_term = (model_terminated_[pred_idx] != 0);
      const Scalar pred_boot = pred_term ? 0.0 : new_v_sim;
      const Scalar pred_priority =
          std::abs((pred_r + gamma_ * pred_boot) - q_table_[pred_idx]);
      push_if_above_threshold(pred_s, pred_a, pred_priority);
    }
  }

  return direct_priority;
}

void PrioritizedSweepingAgent::fit(env::DiscreteEnvironment &env, i64 episodes,
                                   i64 max_steps_per_episode) {
  validate_env_dimensions(env);
  validate_fit_params(episodes, max_steps_per_episode);

  history_.reserve(history_.episode_returns.size() +
                   static_cast<usize>(episodes));

  for (i64 ep = 0; ep < episodes; ++ep) {
    const i64 global_ep = static_cast<i64>(history_.episode_returns.size());
    sync_policy_episode(global_ep);

    StateId s = env.reset();
    Scalar ep_return = 0.0;
    Scalar td_sum = 0.0;
    i64 steps = 0;

    for (i64 step = 0; step < max_steps_per_episode; ++step) {
      const ActionId a = select_policy_action(s);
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
        steps > 0 ? (td_sum / static_cast<Scalar>(steps)) : 0.0);
  }
}

DynaQStateExplanation
PrioritizedSweepingAgent::explain_dyna_state(StateId state) const {
  DynaQStateExplanation out;
  out.base = BaseTabularAgent::explain_state(state);
  out.model_predictions.reserve(static_cast<usize>(num_actions_));

  const usize row = static_cast<usize>(state * num_actions_);
  i64 known_actions = 0;

  for (ActionId a = 0; a < num_actions_; ++a) {
    const usize idx = row + static_cast<usize>(a);
    const bool known = (model_known_[idx] != 0);
    if (known) {
      ++known_actions;
    }
    out.model_predictions.push_back(LearnedTransitionInfo{
        .action = a,
        .known = known,
        .next_state = known ? model_next_state_[idx] : core::kInvalidState,
        .reward = known ? model_reward_[idx] : 0.0,
        .terminated = known ? (model_terminated_[idx] != 0) : false,
    });
  }

  std::ostringstream oss;
  oss << out.base.summary
      << " PrioritizedSweeping model coverage: " << known_actions << "/"
      << num_actions_ << " actions (pending_queue=" << pqueue_.size() << ").";
  out.base.summary = oss.str();

  return out;
}
} // namespace phala::agents
