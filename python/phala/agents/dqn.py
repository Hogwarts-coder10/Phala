# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 V SS Karthik

"""Deep Q-Network agents (`DQN`, `DoubleDQN`, `DuelingDQN`) built on `phala.nn` and `phala.replay`."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Sequence
from pathlib import Path

import numpy as np

from phala import nn
from phala.replay import PrioritizedReplayBuffer, ReplayBuffer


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


class _StandardQNet:
    """Plain MLP Q-network mapping (N, state_dim) -> (N, num_actions)."""

    def __init__(
        self,
        state_dim: int,
        num_actions: int,
        hidden_sizes: Sequence[int],
        activation: nn.Activation,
        seed: int,
    ) -> None:
        self.net = nn.MLP(
            [state_dim, *hidden_sizes, num_actions],
            hidden_activation=activation,
            output_activation=nn.Activation.None_,
            seed=seed,
        )

    def forward(self, x: nn.Tensor) -> nn.Tensor:
        return self.net.forward(x)

    def forward_streams(self, x: nn.Tensor) -> tuple[nn.Tensor, nn.Tensor, nn.Tensor]:
        q = self.net.forward(x)
        q_np = q.numpy()
        v_np = np.max(q_np, axis=1, keepdims=True)
        a_np = q_np - v_np
        return q, nn.Tensor.from_numpy(v_np), nn.Tensor.from_numpy(a_np)

    def parameters(self) -> list[nn.Tensor]:
        return self.net.parameters()

    def zero_grad(self) -> None:
        self.net.zero_grad()

    def hard_update_from(self, source: _StandardQNet) -> None:
        self.net.hard_update_from(source.net)

    def soft_update_from(self, source: _StandardQNet, tau: float) -> None:
        self.net.soft_update_from(source.net, tau)


class _DuelingQNet:
    """Dueling architecture: shared trunk -> V(s) and A(s, a) -> dueling_combine."""

    def __init__(
        self,
        state_dim: int,
        num_actions: int,
        hidden_sizes: Sequence[int],
        activation: nn.Activation,
        seed: int,
    ) -> None:
        if len(hidden_sizes) == 0:
            raise ValueError("DuelingQNet requires at least one hidden layer size.")
        last_hidden = hidden_sizes[-1]
        self.trunk = nn.MLP(
            [state_dim, *hidden_sizes],
            hidden_activation=activation,
            output_activation=activation,
            seed=seed,
        )
        self.value_head = nn.MLP(
            [last_hidden, 1],
            hidden_activation=activation,
            output_activation=nn.Activation.None_,
            seed=seed + 101,
        )
        self.advantage_head = nn.MLP(
            [last_hidden, num_actions],
            hidden_activation=activation,
            output_activation=nn.Activation.None_,
            seed=seed + 202,
        )

    def forward_streams(self, x: nn.Tensor) -> tuple[nn.Tensor, nn.Tensor, nn.Tensor]:
        h = self.trunk.forward(x)
        v = self.value_head.forward(h)
        a = self.advantage_head.forward(h)
        q = nn.dueling_combine(v, a)
        return q, v, a

    def forward(self, x: nn.Tensor) -> nn.Tensor:
        q, _, _ = self.forward_streams(x)
        return q

    def parameters(self) -> list[nn.Tensor]:
        return (
            self.trunk.parameters()
            + self.value_head.parameters()
            + self.advantage_head.parameters()
        )

    def zero_grad(self) -> None:
        self.trunk.zero_grad()
        self.value_head.zero_grad()
        self.advantage_head.zero_grad()

    def hard_update_from(self, source: _DuelingQNet) -> None:
        self.trunk.hard_update_from(source.trunk)
        self.value_head.hard_update_from(source.value_head)
        self.advantage_head.hard_update_from(source.advantage_head)

    def soft_update_from(self, source: _DuelingQNet, tau: float) -> None:
        self.trunk.soft_update_from(source.trunk, tau)
        self.value_head.soft_update_from(source.value_head, tau)
        self.advantage_head.soft_update_from(source.advantage_head, tau)


@dataclass
class DQNConfig:
    """Configuration for DQN, DoubleDQN, and DuelingDQN agents."""

    hidden_sizes: tuple[int, ...] = (64, 64)
    activation: str = "relu"
    learning_rate: float = 1e-3
    discount_factor: float = 0.99
    batch_size: int = 64
    buffer_capacity: int = 50_000
    learning_starts: int = 500
    train_freq: int = 1
    target_update_interval: int = 200
    tau: float = 1.0  # 1.0 = hard update; (0, 1) = soft Polyak update
    epsilon_start: float = 1.0
    epsilon_end: float = 0.05
    epsilon_decay_steps: int = 10_000
    loss_type: str = "huber"  # "huber" or "mse"
    huber_delta: float = 1.0
    max_grad_norm: float = 10.0
    double_dqn: bool = False
    dueling: bool = False
    prioritized: bool = False
    per_alpha: float = 0.6
    per_beta_start: float = 0.4
    per_beta_steps: int = 10_000
    per_eps: float = 1e-6
    seed: int = 42


class DQN:
    """Deep Q-Network agent supporting Double DQN, Dueling heads, and optional PER."""

    def __init__(
        self,
        state_dim: int,
        num_actions: int,
        config: DQNConfig | None = None,
    ) -> None:
        if state_dim <= 0 or num_actions <= 0:
            raise ValueError("state_dim and num_actions must be positive.")

        self.state_dim = int(state_dim)
        self.num_actions = int(num_actions)
        self.config = config if config is not None else DQNConfig()

        cfg = self.config
        if cfg.loss_type not in {"huber", "mse"}:
            raise ValueError(f"Unsupported loss_type: {cfg.loss_type!r}")
        if not (0.0 < cfg.tau <= 1.0):
            raise ValueError("tau must be in (0, 1].")

        act = _resolve_activation(cfg.activation)
        net_cls = _DuelingQNet if cfg.dueling else _StandardQNet
        self.online_net = net_cls(
            self.state_dim, self.num_actions, cfg.hidden_sizes, act, cfg.seed
        )
        self.target_net = net_cls(
            self.state_dim, self.num_actions, cfg.hidden_sizes, act, cfg.seed + 1000
        )
        self.target_net.hard_update_from(self.online_net)

        self.optimizer = nn.Adam(
            self.online_net.parameters(),
            lr=cfg.learning_rate,
            max_grad_norm=cfg.max_grad_norm,
        )

        if cfg.prioritized:
            self.replay_buffer: ReplayBuffer | PrioritizedReplayBuffer = (
                PrioritizedReplayBuffer(
                    capacity=cfg.buffer_capacity,
                    state_dim=self.state_dim,
                    alpha=cfg.per_alpha,
                    beta=cfg.per_beta_start,
                    eps=cfg.per_eps,
                    seed=cfg.seed + 2000,
                )
            )
        else:
            self.replay_buffer = ReplayBuffer(
                capacity=cfg.buffer_capacity,
                state_dim=self.state_dim,
                seed=cfg.seed + 2000,
            )

        self._rng = np.random.default_rng(cfg.seed + 3000)
        self.total_steps: int = 0
        self.update_steps: int = 0
        self.history: dict[str, list[float]] = {
            "episode_rewards": [],
            "episode_lengths": [],
            "losses": [],
            "epsilons": [],
        }

    @property
    def current_epsilon(self) -> float:
        cfg = self.config
        if cfg.epsilon_decay_steps <= 0:
            return cfg.epsilon_end
        frac = min(1.0, self.total_steps / cfg.epsilon_decay_steps)
        return cfg.epsilon_start + frac * (cfg.epsilon_end - cfg.epsilon_start)

    def q_values(self, state: Sequence[float] | np.ndarray) -> np.ndarray:
        arr = np.asarray(state, dtype=np.float64).reshape(1, self.state_dim)
        out = self.online_net.forward(nn.Tensor.from_numpy(arr))
        return np.array(out.numpy()[0], copy=True)

    def predict(
        self,
        state: Sequence[float] | np.ndarray,
        deterministic: bool = True,
    ) -> int:
        if not deterministic and self._rng.random() < self.current_epsilon:
            return int(self._rng.integers(0, self.num_actions))
        return int(np.argmax(self.q_values(state)))

    def compute_targets(
        self,
        rewards: np.ndarray,
        next_states: np.ndarray,
        terminated: np.ndarray,
    ) -> np.ndarray:
        """Compute Bellman targets with strict terminated-only masking (truncated bootstraps)."""
        ns_tensor = nn.Tensor.from_numpy(np.ascontiguousarray(next_states, dtype=np.float64))
        target_next_q = self.target_net.forward(ns_tensor).numpy()

        if self.config.double_dqn:
            online_next_q = self.online_net.forward(ns_tensor).numpy()
            next_actions = np.argmax(online_next_q, axis=1)
            max_next_q = target_next_q[np.arange(len(next_actions)), next_actions]
        else:
            max_next_q = np.max(target_next_q, axis=1)

        not_terminated = 1.0 - terminated.astype(np.float64)
        return rewards + self.config.discount_factor * not_terminated * max_next_q

    def train_step(self) -> float | None:
        """Draw one minibatch from replay and perform a single gradient update."""
        cfg = self.config
        if len(self.replay_buffer) < cfg.batch_size:
            return None

        if isinstance(self.replay_buffer, PrioritizedReplayBuffer):
            frac = (
                min(1.0, self.total_steps / cfg.per_beta_steps)
                if cfg.per_beta_steps > 0
                else 1.0
            )
            beta = cfg.per_beta_start + frac * (1.0 - cfg.per_beta_start)
            self.replay_buffer.set_beta(beta)

            pbatch = self.replay_buffer.sample(cfg.batch_size)
            batch = pbatch.transitions
            is_weights = np.ascontiguousarray(pbatch.weights, dtype=np.float64)
            indices = pbatch.indices
        else:
            batch = self.replay_buffer.sample(cfg.batch_size)
            is_weights = None
            indices = None

        states = np.ascontiguousarray(batch.states, dtype=np.float64)
        actions = [int(a) for a in batch.actions]
        rewards = np.asarray(batch.rewards, dtype=np.float64)
        next_states = np.ascontiguousarray(batch.next_states, dtype=np.float64)
        terminated = np.asarray(batch.terminated, dtype=np.float64)

        targets_np = self.compute_targets(rewards, next_states, terminated)
        targets = nn.Tensor.from_numpy(targets_np)

        self.optimizer.zero_grad()
        q_all = self.online_net.forward(nn.Tensor.from_numpy(states))
        q_pred = nn.gather(q_all, actions)

        if is_weights is not None:
            w_tensor = nn.Tensor.from_numpy(is_weights)
            if cfg.loss_type == "huber":
                loss = nn.weighted_huber_loss(q_pred, targets, w_tensor, cfg.huber_delta)
            else:
                loss = nn.weighted_mse_loss(q_pred, targets, w_tensor)
        else:
            if cfg.loss_type == "huber":
                loss = nn.huber_loss(q_pred, targets, cfg.huber_delta)
            else:
                loss = nn.mse_loss(q_pred, targets)

        loss_val = float(loss.item())
        loss.backward()
        self.optimizer.step()

        if isinstance(self.replay_buffer, PrioritizedReplayBuffer) and indices is not None:
            td_errors = q_pred.numpy() - targets_np
            self.replay_buffer.update_priorities(
                [int(i) for i in indices],
                [float(e) for e in td_errors],
            )

        self.update_steps += 1
        if cfg.tau < 1.0:
            self.target_net.soft_update_from(self.online_net, cfg.tau)
        elif self.update_steps % cfg.target_update_interval == 0:
            self.target_net.hard_update_from(self.online_net)

        self.history["losses"].append(loss_val)
        return loss_val

    def fit(
        self,
        env: Any,
        episodes: int,
        max_steps_per_episode: int = 500,
    ) -> dict[str, list[float]]:
        """Train the agent on a Gymnasium/Phala-style continuous-state environment."""
        cfg = self.config
        for ep in range(episodes):
            obs, _ = env.reset(seed=cfg.seed + ep)
            obs_list = np.asarray(obs, dtype=np.float64).tolist()
            ep_reward = 0.0
            ep_len = 0

            for _ in range(max_steps_per_episode):
                action = self.predict(obs_list, deterministic=False)
                next_obs, reward, terminated, truncated = _unpack_step(env.step(action))
                next_obs_list = np.asarray(next_obs, dtype=np.float64).tolist()

                self.replay_buffer.push(
                    obs_list,
                    int(action),
                    float(reward),
                    next_obs_list,
                    bool(terminated),
                    bool(truncated),
                )

                self.total_steps += 1
                ep_reward += float(reward)
                ep_len += 1

                if (
                    self.total_steps >= cfg.learning_starts
                    and self.total_steps % cfg.train_freq == 0
                ):
                    self.train_step()

                obs_list = next_obs_list
                if terminated or truncated:
                    break

            self.history["episode_rewards"].append(ep_reward)
            self.history["episode_lengths"].append(float(ep_len))
            self.history["epsilons"].append(self.current_epsilon)

        return self.history

    def explain(self, state: Sequence[float] | np.ndarray) -> dict[str, Any]:
        """White-box inspection of Q-values, greedy action, and V/A decomposition."""
        arr = np.asarray(state, dtype=np.float64).reshape(1, self.state_dim)
        q_t, v_t, a_t = self.online_net.forward_streams(nn.Tensor.from_numpy(arr))
        q_vals = np.array(q_t.numpy()[0], copy=True)
        greedy = int(np.argmax(q_vals))

        if self.config.dueling:
            state_value = float(v_t.numpy()[0, 0])
            raw_adv = np.array(a_t.numpy()[0], copy=True)
            centered_adv = raw_adv - float(np.mean(raw_adv))
        else:
            state_value = float(np.max(q_vals))
            centered_adv = q_vals - state_value

        return {
            "state": arr[0].tolist(),
            "q_values": q_vals.tolist(),
            "greedy_action": greedy,
            "state_value": state_value,
            "advantages": centered_adv.tolist(),
            "dueling": self.config.dueling,
            "double_dqn": self.config.double_dqn,
            "prioritized": self.config.prioritized,
            "epsilon": self.current_epsilon,
        }

    def save(self, path: str | Path) -> Path:
        """Save agent config, training counters, and online/target weights to `.npz`."""
        from phala.agents.serialization import save_checkpoint

        return save_checkpoint(
            path,
            agent_type="DQN",
            state_dim=self.state_dim,
            num_actions=self.num_actions,
            config=self.config,
            networks={"online_net": self.online_net, "target_net": self.target_net},
            extra={
                "total_steps": self.total_steps,
                "update_steps": self.update_steps,
            },
        )

    @classmethod
    def load(cls, path: str | Path) -> DQN:
        """Restore a `DQN` (including `DoubleDQN` / `DuelingDQN`) from a `.npz` checkpoint."""
        from phala.agents.serialization import load_checkpoint, restore_network_weights

        meta, nets = load_checkpoint(path, expected_agent_type="DQN")
        cfg_dict = dict(meta["config"])
        if "hidden_sizes" in cfg_dict:
            cfg_dict["hidden_sizes"] = tuple(cfg_dict["hidden_sizes"])

        agent = cls(
            state_dim=meta["state_dim"],
            num_actions=meta["num_actions"],
            config=DQNConfig(**cfg_dict),
        )
        restore_network_weights(agent.online_net, nets["online_net"])
        restore_network_weights(agent.target_net, nets["target_net"])
        extra = meta.get("extra", {})
        agent.total_steps = int(extra.get("total_steps", 0))
        agent.update_steps = int(extra.get("update_steps", 0))
        return agent



class DoubleDQN(DQN):
    """Convenience subclass enabling Double Q-learning target decoupling."""

    def __init__(
        self,
        state_dim: int,
        num_actions: int,
        config: DQNConfig | None = None,
    ) -> None:
        cfg = config if config is not None else DQNConfig()
        cfg.double_dqn = True
        super().__init__(state_dim, num_actions, cfg)


class DuelingDQN(DQN):
    """Convenience subclass enabling Dueling V(s) + A(s, a) architecture."""

    def __init__(
        self,
        state_dim: int,
        num_actions: int,
        config: DQNConfig | None = None,
    ) -> None:
        cfg = config if config is not None else DQNConfig()
        cfg.dueling = True
        super().__init__(state_dim, num_actions, cfg)

