# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 V SS Karthik

"""Advantage Actor-Critic (A2C) and shared Generalized Advantage Estimation (GAE)."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Sequence

import numpy as np

from phala import nn


def _resolve_activation(name: str) -> nn.Activation:
    key = name.lower()
    if key == "relu":
        return nn.Activation.ReLU
    if key in {"leaky_relu", "leakyrelu"}:
        return nn.Activation.LeakyReLU
    if key == "gelu":
        return nn.Activation.GeLU
    if key == "tanh":
        return nn.Activation.Tanh
    if key == "none":
        return nn.Activation.None_
    raise ValueError(f"Unsupported activation: {name!r}")


def _unpack_reset(result: Any) -> Any:
    if isinstance(result, tuple):
        return result[0]
    if hasattr(result, "observation"):
        return result.observation
    return result


def _unpack_step(result: Any) -> tuple[Any, float, bool, bool]:
    if hasattr(result, "observation"):
        return (
            result.observation,
            float(result.reward),
            bool(result.terminated),
            bool(result.truncated),
        )
    obs, reward, terminated, truncated, *_ = result
    return obs, float(reward), bool(terminated), bool(truncated)


def compute_gae(
    rewards: Sequence[float] | np.ndarray,
    values: Sequence[float] | np.ndarray,
    next_value: float,
    terminated: Sequence[bool] | np.ndarray,
    truncated: Sequence[bool] | np.ndarray | None = None,
    gamma: float = 0.99,
    gae_lambda: float = 0.95,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute Generalized Advantage Estimation (GAE) and lambda-returns.

    Bootstraps with V(s_{t+1}) on time-limit truncation (truncated=True,
    terminated=False) while still cutting the GAE trace across episode bounds.
    """
    r = np.asarray(rewards, dtype=np.float64)
    v = np.asarray(values, dtype=np.float64)
    term = np.asarray(terminated, dtype=bool)
    n = len(r)

    if n == 0:
        raise ValueError("Cannot compute GAE on an empty rollout.")
    if len(v) != n or len(term) != n:
        raise ValueError("rewards, values, and terminated must have equal length.")

    if truncated is None:
        trunc = np.zeros(n, dtype=bool)
    else:
        trunc = np.asarray(truncated, dtype=bool)
        if len(trunc) != n:
            raise ValueError("truncated must have the same length as rewards.")

    advantages = np.empty(n, dtype=np.float64)
    last_gae = 0.0

    for t in range(n - 1, -1, -1):
        v_next = float(next_value) if t == n - 1 else float(v[t + 1])
        non_terminal = 0.0 if term[t] else 1.0
        non_done = 0.0 if (term[t] or trunc[t]) else 1.0

        delta = float(r[t]) + gamma * v_next * non_terminal - float(v[t])
        last_gae = delta + gamma * gae_lambda * non_done * last_gae
        advantages[t] = last_gae

    returns = advantages + v
    return advantages, returns


@dataclass
class A2CConfig:
    """Configuration for Advantage Actor-Critic (A2C) with GAE."""

    hidden_sizes: tuple[int, ...] = (64, 64)
    activation: str = "tanh"
    policy_lr: float = 3e-3
    value_lr: float = 1e-2
    discount_factor: float = 0.99
    gae_lambda: float = 0.95
    n_steps: int = 32
    normalize_advantages: bool = True
    entropy_coef: float = 0.01
    max_grad_norm: float = 10.0
    seed: int = 42


class A2C:
    """On-policy Advantage Actor-Critic agent built on `phala.nn`."""

    def __init__(
        self,
        state_dim: int,
        num_actions: int,
        config: A2CConfig | None = None,
    ) -> None:
        if state_dim <= 0 or num_actions <= 0:
            raise ValueError("state_dim and num_actions must be positive.")

        self.state_dim = int(state_dim)
        self.num_actions = int(num_actions)
        self.config = config if config is not None else A2CConfig()

        cfg = self.config
        if not (0.0 <= cfg.discount_factor <= 1.0):
            raise ValueError("discount_factor must be in [0, 1].")
        if not (0.0 <= cfg.gae_lambda <= 1.0):
            raise ValueError("gae_lambda must be in [0, 1].")
        if cfg.n_steps <= 0:
            raise ValueError("n_steps must be positive.")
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
        }

    def action_probs(self, state: Sequence[float] | np.ndarray) -> np.ndarray:
        arr = np.asarray(state, dtype=np.float64).reshape(1, self.state_dim)
        logits = self.policy_net.forward(nn.Tensor.from_numpy(arr))
        probs = nn.softmax(logits).numpy()[0]
        return np.array(probs, copy=True)

    def value(self, state: Sequence[float] | np.ndarray) -> float:
        arr = np.asarray(state, dtype=np.float64).reshape(1, self.state_dim)
        return float(self.value_net.forward(nn.Tensor.from_numpy(arr)).numpy()[0, 0])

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
        rewards: Sequence[float],
        terminated: Sequence[bool],
        truncated: Sequence[bool],
        next_state: Sequence[float] | np.ndarray,
    ) -> dict[str, float]:
        """Perform one A2C actor + critic update over an n-step rollout."""
        t_len = len(rewards)
        if t_len == 0:
            raise ValueError("Cannot update on an empty rollout.")
        if len(states) != t_len or len(actions) != t_len:
            raise ValueError("states, actions, and rewards must have equal length.")

        cfg = self.config
        states_np = np.ascontiguousarray(states, dtype=np.float64).reshape(t_len, self.state_dim)
        actions_list = [int(a) for a in actions]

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

        # Critic update: V_phi(s_t) -> G_t^(lambda)
        self.value_opt.zero_grad()
        v_pred = self.value_net.forward(nn.Tensor.from_numpy(states_np))
        v_target = nn.Tensor.from_numpy(np.ascontiguousarray(returns_np, dtype=np.float64).reshape(t_len, 1))
        v_loss = nn.mse_loss(v_pred, v_target)
        value_loss_val = float(v_loss.item())
        v_loss.backward()
        self.value_opt.step()

        adv_used = advantages_np.copy()
        if cfg.normalize_advantages and t_len > 1:
            std = float(np.std(adv_used))
            if std > 1e-8:
                adv_used = (adv_used - float(np.mean(adv_used))) / std

        # Actor update: minimize mean(-log_pi(a_t | s_t) * A_t) - entropy_coef * H(pi)
        self.policy_opt.zero_grad()
        logits = self.policy_net.forward(nn.Tensor.from_numpy(states_np))
        log_probs = nn.log_softmax(logits)
        chosen_log_probs = nn.gather(log_probs, actions_list)

        neg_adv = nn.Tensor.from_numpy(np.ascontiguousarray(-adv_used, dtype=np.float64))
        pg_loss = nn.mean(nn.mul(chosen_log_probs, neg_adv))

        probs = nn.softmax(logits)
        p_log_p = nn.mul(probs, log_probs)
        entropy_val = float(-np.sum(p_log_p.numpy()) / t_len)

        if cfg.entropy_coef > 0.0:
            ent_scale = nn.Tensor.from_numpy(
                np.full((t_len, self.num_actions), cfg.entropy_coef / t_len, dtype=np.float64)
            )
            ent_term = nn.sum(nn.mul(p_log_p, ent_scale))
            total_loss = nn.add(pg_loss, ent_term)
        else:
            total_loss = pg_loss

        policy_loss_val = float(pg_loss.item())
        total_loss.backward()
        self.policy_opt.step()

        self.history["policy_losses"].append(policy_loss_val)
        self.history["value_losses"].append(value_loss_val)
        self.history["entropies"].append(entropy_val)

        return {
            "policy_loss": policy_loss_val,
            "value_loss": value_loss_val,
            "entropy": entropy_val,
        }

    def fit(
        self,
        env: Any,
        episodes: int,
        max_steps_per_episode: int = 500,
    ) -> dict[str, list[float]]:
        """Train A2C across episodes using n-step GAE rollouts."""
        cfg = self.config
        for ep in range(episodes):
            obs = _unpack_reset(env.reset(seed=cfg.seed + ep))
            obs_list = np.asarray(obs, dtype=np.float64).tolist()

            ep_reward = 0.0
            ep_len = 0

            r_states: list[list[float]] = []
            r_actions: list[int] = []
            r_rewards: list[float] = []
            r_terminated: list[bool] = []
            r_truncated: list[bool] = []

            for _ in range(max_steps_per_episode):
                action = self.predict(obs_list, deterministic=False)
                next_obs, reward, terminated, truncated = _unpack_step(env.step(action))
                next_obs_list = np.asarray(next_obs, dtype=np.float64).tolist()

                r_states.append(obs_list)
                r_actions.append(int(action))
                r_rewards.append(float(reward))
                r_terminated.append(terminated)
                r_truncated.append(truncated)

                ep_reward += float(reward)
                ep_len += 1
                self.total_steps += 1
                obs_list = next_obs_list

                done = terminated or truncated
                if len(r_rewards) >= cfg.n_steps or done:
                    self.update_rollout(
                        states=r_states,
                        actions=r_actions,
                        rewards=r_rewards,
                        terminated=r_terminated,
                        truncated=r_truncated,
                        next_state=obs_list,
                    )
                    r_states.clear()
                    r_actions.clear()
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
        }


    def save(self, path: str | Path) -> Path:
        """Save agent config, training metadata, and actor/critic weights to `.npz`."""
        from phala.agents.serialization import save_checkpoint

        return save_checkpoint(
            path,
            agent_type="A2C",
            state_dim=self.state_dim,
            num_actions=self.num_actions,
            config=self.config,
            networks={"policy_net": self.policy_net, "value_net": self.value_net},
            extra={"total_steps": self.total_steps},
        )
    
    @classmethod
    def load(cls, path: str | Path) -> A2C:
        """Restore an `A2C` agent from a `.npz` checkpoint."""
        from phala.agents.serialization import load_checkpoint, restore_network_weights

        meta, nets = load_checkpoint(path, expected_agent_type="A2C")
        cfg_dict = dict(meta["config"])
        if "hidden_sizes" in cfg_dict:
            cfg_dict["hidden_sizes"] = tuple(cfg_dict["hidden_sizes"])

        agent = cls(
            state_dim=meta["state_dim"],
            num_actions=meta["num_actions"],
            config=A2CConfig(**cfg_dict),
        )
        restore_network_weights(agent.policy_net, nets["policy_net"])
        restore_network_weights(agent.value_net, nets["value_net"])
        agent.total_steps = int(meta.get("extra", {}).get("total_steps", 0))
        return agent

