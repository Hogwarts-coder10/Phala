# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 V SS Karthik

"""
REINFORCE (Monte Carlo Policy Gradient) with optional value baseline and entropy bonus.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Sequence
from pathlib import Path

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


@dataclass
class REINFORCEConfig:
    """Configuration for REINFORCE with optional learned value baseline."""

    hidden_sizes: tuple[int, ...] = (64, 64)
    activation: str = "tanh"
    policy_lr: float = 1e-2
    value_lr: float = 1e-2
    discount_factor: float = 0.99
    use_baseline: bool = True
    normalize_returns: bool = True
    entropy_coef: float = 0.01
    max_grad_norm: float = 10.0
    seed: int = 42


class REINFORCE:
    """On-policy Monte Carlo Policy Gradient agent built on `phala.nn`."""

    def __init__(
        self,
        state_dim: int,
        num_actions: int,
        config: REINFORCEConfig | None = None,
    ) -> None:
        if state_dim <= 0 or num_actions <= 0:
            raise ValueError("state_dim and num_actions must be positive.")

        self.state_dim = int(state_dim)
        self.num_actions = int(num_actions)
        self.config = config if config is not None else REINFORCEConfig()

        cfg = self.config
        if not (0.0 <= cfg.discount_factor <= 1.0):
            raise ValueError("discount_factor must be in [0, 1].")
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

        self.value_net: nn.MLP | None = None
        self.value_opt: nn.Adam | None = None
        if cfg.use_baseline:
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

    def predict(
        self,
        state: Sequence[float] | np.ndarray,
        deterministic: bool = False,
    ) -> int:
        probs = self.action_probs(state)
        if deterministic:
            return int(np.argmax(probs))
        # Guard tiny float drift before categorical sampling
        probs = np.maximum(probs, 0.0)
        probs /= np.sum(probs)
        return int(self._rng.choice(self.num_actions, p=probs))

    def compute_returns(self, rewards: Sequence[float]) -> np.ndarray:
        """Compute discounted Monte Carlo returns G_t from episode rewards."""
        gamma = self.config.discount_factor
        n = len(rewards)
        returns = np.empty(n, dtype=np.float64)
        running = 0.0
        for t in range(n - 1, -1, -1):
            running = float(rewards[t]) + gamma * running
            returns[t] = running
        return returns

    def update_episode(
        self,
        states: Sequence[Sequence[float] | np.ndarray],
        actions: Sequence[int],
        rewards: Sequence[float],
    ) -> dict[str, float]:
        """Perform one on-policy REINFORCE update over a completed episode."""
        t_len = len(rewards)
        if t_len == 0:
            raise ValueError("Cannot update on an empty episode.")
        if len(states) != t_len or len(actions) != t_len:
            raise ValueError("states, actions, and rewards must have equal length.")

        cfg = self.config
        states_np = np.ascontiguousarray(states, dtype=np.float64).reshape(t_len, self.state_dim)
        actions_list = [int(a) for a in actions]
        returns_np = self.compute_returns(rewards)

        value_loss_val = 0.0
        if self.value_net is not None and self.value_opt is not None:
            # 1. Estimate advantages A_t = G_t - V(s_t) with detached baseline
            values_pred_np = (
                self.value_net.forward(nn.Tensor.from_numpy(states_np))
                .numpy()
                .reshape(t_len)
            )
            advantages_np = returns_np - values_pred_np

            # 2. Fit value baseline V_phi(s_t) -> G_t
            self.value_opt.zero_grad()
            v_pred = self.value_net.forward(nn.Tensor.from_numpy(states_np))
            v_target = nn.Tensor.from_numpy(returns_np.reshape(t_len, 1))
            v_loss = nn.mse_loss(v_pred, v_target)
            value_loss_val = float(v_loss.item())
            v_loss.backward()
            self.value_opt.step()
        else:
            advantages_np = returns_np.copy()

        if cfg.normalize_returns and t_len > 1:
            std = float(np.std(advantages_np))
            if std > 1e-8:
                advantages_np = (advantages_np - float(np.mean(advantages_np))) / std

        # Policy update: minimize mean(-log_pi(a_t | s_t) * A_t) - entropy_coef * H(pi)
        self.policy_opt.zero_grad()
        logits = self.policy_net.forward(nn.Tensor.from_numpy(states_np))
        log_probs = nn.log_softmax(logits)
        chosen_log_probs = nn.gather(log_probs, actions_list)

        neg_adv = nn.Tensor.from_numpy(np.ascontiguousarray(-advantages_np, dtype=np.float64))
        pg_loss = nn.mean(nn.mul(chosen_log_probs, neg_adv))

        probs = nn.softmax(logits)
        p_log_p = nn.mul(probs, log_probs)
        entropy_val = float(-np.sum(p_log_p.numpy()) / t_len)

        if cfg.entropy_coef > 0.0:
            # Adding +(entropy_coef / T) * sum(p * log p) maximizes entropy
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
        """Train REINFORCE over full episodes."""
        cfg = self.config
        for ep in range(episodes):
            obs = _unpack_reset(env.reset(seed=cfg.seed + ep))
            obs_list = np.asarray(obs, dtype=np.float64).tolist()

            ep_states: list[list[float]] = []
            ep_actions: list[int] = []
            ep_rewards: list[float] = []

            for _ in range(max_steps_per_episode):
                action = self.predict(obs_list, deterministic=False)
                next_obs, reward, terminated, truncated = _unpack_step(env.step(action))

                ep_states.append(obs_list)
                ep_actions.append(int(action))
                ep_rewards.append(float(reward))

                self.total_steps += 1
                obs_list = np.asarray(next_obs, dtype=np.float64).tolist()
                if terminated or truncated:
                    break

            self.update_episode(ep_states, ep_actions, ep_rewards)
            self.history["episode_rewards"].append(float(sum(ep_rewards)))
            self.history["episode_lengths"].append(float(len(ep_rewards)))

        return self.history

    def explain(self, state: Sequence[float] | np.ndarray) -> dict[str, Any]:
        """White-box inspection of logits, probabilities, entropy, and baseline V(s)."""
        arr = np.asarray(state, dtype=np.float64).reshape(1, self.state_dim)
        x = nn.Tensor.from_numpy(arr)
        logits_t = self.policy_net.forward(x)
        probs_t = nn.softmax(logits_t)
        log_probs_t = nn.log_softmax(logits_t)

        logits = np.array(logits_t.numpy()[0], copy=True)
        probs = np.array(probs_t.numpy()[0], copy=True)
        log_probs = np.array(log_probs_t.numpy()[0], copy=True)
        entropy = float(-np.sum(probs * log_probs))

        state_value: float | None = None
        if self.value_net is not None:
            state_value = float(self.value_net.forward(x).numpy()[0, 0])

        return {
            "state": arr[0].tolist(),
            "logits": logits.tolist(),
            "action_probs": probs.tolist(),
            "entropy": entropy,
            "greedy_action": int(np.argmax(probs)),
            "state_value": state_value,
            "use_baseline": self.config.use_baseline,
        }

    def save(self, path: str | Path) -> Path:
        """Save agent config, training metadata, and policy (plus optional baseline) weights."""
        from phala.agents.serialization import save_checkpoint

        networks: dict[str, Any] = {"policy_net": self.policy_net}
        if self.value_net is not None:
            networks["value_net"] = self.value_net

        return save_checkpoint(
            path,
            agent_type="REINFORCE",
            state_dim=self.state_dim,
            num_actions=self.num_actions,
            config=self.config,
            networks=networks,
            extra={"total_steps": self.total_steps},
        )

    @classmethod
    def load(cls, path: str | Path) -> REINFORCE:
        """Restore a `REINFORCE` agent from a `.npz` checkpoint."""
        from phala.agents.serialization import load_checkpoint, restore_network_weights

        meta, nets = load_checkpoint(path, expected_agent_type="REINFORCE")
        cfg_dict = dict(meta["config"])
        if "hidden_sizes" in cfg_dict:
            cfg_dict["hidden_sizes"] = tuple(cfg_dict["hidden_sizes"])

        agent = cls(
            state_dim=meta["state_dim"],
            num_actions=meta["num_actions"],
            config=REINFORCEConfig(**cfg_dict),
        )
        restore_network_weights(agent.policy_net, nets["policy_net"])
        if agent.value_net is not None and "value_net" in nets:
            restore_network_weights(agent.value_net, nets["value_net"])
        agent.total_steps = int(meta.get("extra", {}).get("total_steps", 0))
        return agent


