# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 V SS Karthik

"""Proximal Policy Optimization (PPO-Clip) built on `phala.nn`."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Sequence

import numpy as np

from phala import nn
from phala.agents.actor_critic import (
    _resolve_activation,
    _unpack_reset,
    _unpack_step,
    compute_gae,
)


@dataclass
class PPOConfig:
    """Configuration for PPO-Clip with GAE and optional KL early stopping."""

    hidden_sizes: tuple[int, ...] = (64, 64)
    activation: str = "tanh"
    policy_lr: float = 3e-3
    value_lr: float = 1e-2
    discount_factor: float = 0.99
    gae_lambda: float = 0.95
    clip_eps: float = 0.2
    rollout_steps: int = 256
    update_epochs: int = 4
    minibatch_size: int = 64
    normalize_advantages: bool = True
    entropy_coef: float = 0.01
    target_kl: float | None = 0.03
    max_grad_norm: float = 1.0
    seed: int = 42


class PPO:
    """On-policy PPO-Clip agent reusing `compute_gae` and `phala.nn`."""

    def __init__(
        self,
        state_dim: int,
        num_actions: int,
        config: PPOConfig | None = None,
    ) -> None:
        if state_dim <= 0 or num_actions <= 0:
            raise ValueError("state_dim and num_actions must be positive.")

        self.state_dim = int(state_dim)
        self.num_actions = int(num_actions)
        self.config = config if config is not None else PPOConfig()

        cfg = self.config
        if not (0.0 <= cfg.discount_factor <= 1.0):
            raise ValueError("discount_factor must be in [0, 1].")
        if not (0.0 <= cfg.gae_lambda <= 1.0):
            raise ValueError("gae_lambda must be in [0, 1].")
        if cfg.clip_eps <= 0.0:
            raise ValueError("clip_eps must be > 0.")
        if cfg.rollout_steps <= 0 or cfg.update_epochs <= 0 or cfg.minibatch_size <= 0:
            raise ValueError("rollout_steps, update_epochs, and minibatch_size must be positive.")
        if cfg.entropy_coef < 0.0:
            raise ValueError("entropy_coef must be >= 0.")

        act = _resolve_activation(cfg.activation)
        self.policy_net = nn.MLP(
            [self.state_dim, *cfg.hidden_sizes, self.num_actions],
            hidden_activation=act,
            output_activation=nn.Activation.None_,
            seed=cfg.seed,
        )
        self.policy_opt = nn.Adam(
            self.policy_net.parameters(),
            lr=cfg.policy_lr,
            max_grad_norm=cfg.max_grad_norm,
        )

        self.value_net = nn.MLP(
            [self.state_dim, *cfg.hidden_sizes, 1],
            hidden_activation=act,
            output_activation=nn.Activation.None_,
            seed=cfg.seed + 500,
        )
        self.value_opt = nn.Adam(
            self.value_net.parameters(),
            lr=cfg.value_lr,
            max_grad_norm=cfg.max_grad_norm,
        )

        self._rng = np.random.default_rng(cfg.seed + 1000)
        self.total_steps: int = 0
        self.history: dict[str, list[float]] = {
            "episode_rewards": [],
            "episode_lengths": [],
            "policy_losses": [],
            "value_losses": [],
            "entropies": [],
            "approx_kl": [],
            "clip_fractions": [],
        }

    def action_probs(self, state: Sequence[float] | np.ndarray) -> np.ndarray:
        arr = np.asarray(state, dtype=np.float64).reshape(1, self.state_dim)
        logits = self.policy_net.forward(nn.Tensor.from_numpy(arr))
        probs = nn.softmax(logits).numpy()[0]
        return np.array(probs, copy=True)

    def value(self, state: Sequence[float] | np.ndarray) -> float:
        arr = np.asarray(state, dtype=np.float64).reshape(1, self.state_dim)
        return float(self.value_net.forward(nn.Tensor.from_numpy(arr)).numpy()[0, 0])

    def _sample_action_with_log_prob(self, state: Sequence[float] | np.ndarray) -> tuple[int, float]:
        arr = np.asarray(state, dtype=np.float64).reshape(1, self.state_dim)
        logits = self.policy_net.forward(nn.Tensor.from_numpy(arr))
        probs = np.array(nn.softmax(logits).numpy()[0], copy=True)
        log_probs = np.array(nn.log_softmax(logits).numpy()[0], copy=True)

        probs = np.maximum(probs, 0.0)
        probs /= np.sum(probs)
        action = int(self._rng.choice(self.num_actions, p=probs))
        return action, float(log_probs[action])

    def predict(
        self,
        state: Sequence[float] | np.ndarray,
        deterministic: bool = False,
    ) -> int:
        probs = self.action_probs(state)
        if deterministic:
            return int(np.argmax(probs))
        probs = np.maximum(probs, 0.0)
        probs /= np.sum(probs)
        return int(self._rng.choice(self.num_actions, p=probs))

    def update_rollout(
        self,
        states: Sequence[Sequence[float] | np.ndarray],
        actions: Sequence[int],
        old_log_probs: Sequence[float],
        rewards: Sequence[float],
        terminated: Sequence[bool],
        truncated: Sequence[bool],
        next_state: Sequence[float] | np.ndarray,
    ) -> dict[str, float]:
        """Run multi-epoch clipped PPO updates over a collected rollout."""
        t_len = len(rewards)
        if t_len == 0:
            raise ValueError("Cannot update on an empty rollout.")
        if not (len(states) == len(actions) == len(old_log_probs) == t_len):
            raise ValueError("states, actions, old_log_probs, and rewards must have equal length.")

        cfg = self.config
        states_np = np.ascontiguousarray(states, dtype=np.float64).reshape(t_len, self.state_dim)
        actions_np = np.asarray(actions, dtype=np.int64)
        old_lp_np = np.asarray(old_log_probs, dtype=np.float64)

        values_np = (
            self.value_net.forward(nn.Tensor.from_numpy(states_np))
            .numpy()
            .reshape(t_len)
        )
        next_val = 0.0 if terminated[-1] else self.value(next_state)

        advantages_np, returns_np = compute_gae(
            rewards=rewards,
            values=values_np,
            next_value=next_val,
            terminated=terminated,
            truncated=truncated,
            gamma=cfg.discount_factor,
            gae_lambda=cfg.gae_lambda,
        )

        if cfg.normalize_advantages and t_len > 1:
            std = float(np.std(advantages_np))
            if std > 1e-8:
                advantages_np = (advantages_np - float(np.mean(advantages_np))) / std

        policy_losses: list[float] = []
        value_losses: list[float] = []
        entropies: list[float] = []
        approx_kls: list[float] = []
        clip_fracs: list[float] = []

        mb_size = min(cfg.minibatch_size, t_len)
        stop_early = False

        for _ in range(cfg.update_epochs):
            indices = self._rng.permutation(t_len)
            for start in range(0, t_len, mb_size):
                mb_idx = indices[start : start + mb_size]
                mb_len = len(mb_idx)
                if mb_len == 0:
                    continue

                mb_states = np.ascontiguousarray(states_np[mb_idx], dtype=np.float64)
                mb_actions = [int(a) for a in actions_np[mb_idx]]
                mb_old_lp = old_lp_np[mb_idx]
                mb_adv = advantages_np[mb_idx]
                mb_ret = np.ascontiguousarray(returns_np[mb_idx], dtype=np.float64).reshape(mb_len, 1)

                # --- Policy (Actor) update ---
                self.policy_opt.zero_grad()
                logits = self.policy_net.forward(nn.Tensor.from_numpy(mb_states))
                log_probs = nn.log_softmax(logits)
                chosen_log_probs = nn.gather(log_probs, mb_actions)

                new_lp_np = np.asarray(chosen_log_probs.numpy(), dtype=np.float64).reshape(mb_len)
                log_ratio = np.clip(new_lp_np - mb_old_lp, -20.0, 20.0)
                ratio = np.exp(log_ratio)

                surr1 = ratio * mb_adv
                surr2 = np.clip(ratio, 1.0 - cfg.clip_eps, 1.0 + cfg.clip_eps) * mb_adv
                p_loss_val = float(-np.mean(np.minimum(surr1, surr2)))

                # Exact derivative d(-min(surr1, surr2)) / d(log_pi)
                clipped_pos = (mb_adv >= 0.0) & (ratio > 1.0 + cfg.clip_eps)
                clipped_neg = (mb_adv < 0.0) & (ratio < 1.0 - cfg.clip_eps)
                grad_w = np.where(clipped_pos | clipped_neg, 0.0, -ratio * mb_adv)
                grad_w_t = nn.Tensor.from_numpy(np.ascontiguousarray(grad_w, dtype=np.float64))

                pg_surrogate = nn.mean(nn.mul(chosen_log_probs, grad_w_t))

                probs = nn.softmax(logits)
                p_log_p = nn.mul(probs, log_probs)
                entropy_val = float(-np.sum(p_log_p.numpy()) / mb_len)

                if cfg.entropy_coef > 0.0:
                    ent_scale = nn.Tensor.from_numpy(
                        np.full((mb_len, self.num_actions), cfg.entropy_coef / mb_len, dtype=np.float64)
                    )
                    total_policy_loss = nn.add(pg_surrogate, nn.sum(nn.mul(p_log_p, ent_scale)))
                else:
                    total_policy_loss = pg_surrogate

                total_policy_loss.backward()
                self.policy_opt.step()

                # --- Value (Critic) update ---
                self.value_opt.zero_grad()
                v_pred = self.value_net.forward(nn.Tensor.from_numpy(mb_states))
                v_target = nn.Tensor.from_numpy(mb_ret)
                v_loss = nn.mse_loss(v_pred, v_target)
                v_loss_val = float(v_loss.item())
                v_loss.backward()
                self.value_opt.step()

                approx_kl = float(np.mean((ratio - 1.0) - log_ratio))
                clip_frac = float(np.mean(np.abs(ratio - 1.0) > cfg.clip_eps))

                policy_losses.append(p_loss_val)
                value_losses.append(v_loss_val)
                entropies.append(entropy_val)
                approx_kls.append(approx_kl)
                clip_fracs.append(clip_frac)

                if cfg.target_kl is not None and approx_kl > 1.5 * cfg.target_kl:
                    stop_early = True
                    break

            if stop_early:
                break

        stats = {
            "policy_loss": float(np.mean(policy_losses)),
            "value_loss": float(np.mean(value_losses)),
            "entropy": float(np.mean(entropies)),
            "approx_kl": float(np.mean(approx_kls)),
            "clip_fraction": float(np.mean(clip_fracs)),
        }
        self.history["policy_losses"].append(stats["policy_loss"])
        self.history["value_losses"].append(stats["value_loss"])
        self.history["entropies"].append(stats["entropy"])
        self.history["approx_kl"].append(stats["approx_kl"])
        self.history["clip_fractions"].append(stats["clip_fraction"])
        return stats

    def fit(
        self,
        env: Any,
        episodes: int,
        max_steps_per_episode: int = 500,
    ) -> dict[str, list[float]]:
        """Train PPO-Clip across episodes using fixed-length rollouts."""
        cfg = self.config
        r_states: list[list[float]] = []
        r_actions: list[int] = []
        r_log_probs: list[float] = []
        r_rewards: list[float] = []
        r_terminated: list[bool] = []
        r_truncated: list[bool] = []

        for ep in range(episodes):
            obs = _unpack_reset(env.reset(seed=cfg.seed + ep))
            obs_list = np.asarray(obs, dtype=np.float64).tolist()

            ep_reward = 0.0
            ep_len = 0

            for _ in range(max_steps_per_episode):
                action, log_prob = self._sample_action_with_log_prob(obs_list)
                next_obs, reward, terminated, truncated = _unpack_step(env.step(action))
                next_obs_list = np.asarray(next_obs, dtype=np.float64).tolist()

                r_states.append(obs_list)
                r_actions.append(action)
                r_log_probs.append(log_prob)
                r_rewards.append(float(reward))
                r_terminated.append(terminated)
                r_truncated.append(truncated)

                ep_reward += float(reward)
                ep_len += 1
                self.total_steps += 1
                obs_list = next_obs_list

                done = terminated or truncated
                if len(r_rewards) >= cfg.rollout_steps or (done and ep == episodes - 1):
                    self.update_rollout(
                        states=r_states,
                        actions=r_actions,
                        old_log_probs=r_log_probs,
                        rewards=r_rewards,
                        terminated=r_terminated,
                        truncated=r_truncated,
                        next_state=obs_list,
                    )
                    r_states.clear()
                    r_actions.clear()
                    r_log_probs.clear()
                    r_rewards.clear()
                    r_terminated.clear()
                    r_truncated.clear()

                if done:
                    break

            self.history["episode_rewards"].append(ep_reward)
            self.history["episode_lengths"].append(float(ep_len))

        return self.history

    def explain(self, state: Sequence[float] | np.ndarray) -> dict[str, Any]:
        """White-box inspection of policy logits, probabilities, entropy, and V(s)."""
        arr = np.asarray(state, dtype=np.float64).reshape(1, self.state_dim)
        x = nn.Tensor.from_numpy(arr)
        logits_t = self.policy_net.forward(x)
        probs_t = nn.softmax(logits_t)
        log_probs_t = nn.log_softmax(logits_t)

        logits = np.array(logits_t.numpy()[0], copy=True)
        probs = np.array(probs_t.numpy()[0], copy=True)
        log_probs = np.array(log_probs_t.numpy()[0], copy=True)
        entropy = float(-np.sum(probs * log_probs))
        state_value = float(self.value_net.forward(x).numpy()[0, 0])

        return {
            "state": arr[0].tolist(),
            "logits": logits.tolist(),
            "action_probs": probs.tolist(),
            "entropy": entropy,
            "greedy_action": int(np.argmax(probs)),
            "state_value": state_value,
            "clip_eps": self.config.clip_eps,
        }

    def save(self, path: str | Path) -> Path:
        """Save agent config, training metadata, and actor/critic weights to `.npz`."""
        from phala.agents.serialization import save_checkpoint

        return save_checkpoint(
            path,
            agent_type="PPO",
            state_dim=self.state_dim,
            num_actions=self.num_actions,
            config=self.config,
            networks={"policy_net": self.policy_net, "value_net": self.value_net},
            extra={"total_steps": self.total_steps},
        )

    @classmethod
    def load(cls, path: str | Path) -> PPO:
        """Restore a `PPO` agent from a `.npz` checkpoint."""
        from phala.agents.serialization import load_checkpoint, restore_network_weights

        meta, nets = load_checkpoint(path, expected_agent_type="PPO")
        cfg_dict = dict(meta["config"])
        if "hidden_sizes" in cfg_dict:
            cfg_dict["hidden_sizes"] = tuple(cfg_dict["hidden_sizes"])

        agent = cls(
            state_dim=meta["state_dim"],
            num_actions=meta["num_actions"],
            config=PPOConfig(**cfg_dict),
        )
        restore_network_weights(agent.policy_net, nets["policy_net"])
        restore_network_weights(agent.value_net, nets["value_net"])
        agent.total_steps = int(meta.get("extra", {}).get("total_steps", 0))
        return agent

