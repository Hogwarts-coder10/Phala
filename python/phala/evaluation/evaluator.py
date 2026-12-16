# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 V SS Karthik

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from typing import Any

import numpy as np
import numpy.typing as npt

from phala.env.base import Environment


@dataclass(frozen=True)
class EvalConfig:
    """Configuration for decoupled policy evaluation."""

    episodes: int = 20
    max_steps: int = 1000
    deterministic: bool = True
    seeds: Sequence[int] | None = None
    success_threshold: float | None = None

    def __post_init__(self) -> None:
        if self.episodes <= 0:
            raise ValueError(f"episodes must be > 0, got {self.episodes}")
        if self.max_steps <= 0:
            raise ValueError(f"max_steps must be > 0, got {self.max_steps}")


@dataclass(frozen=True)
class EvalMetrics:
    """Aggregated statistical metrics from policy evaluation."""

    mean_return: float
    std_return: float
    min_return: float
    max_return: float
    mean_length: float
    std_length: float
    success_rate: float | None
    episode_returns: npt.NDArray[np.float64] = field(repr=False)
    episode_lengths: npt.NDArray[np.int64] = field(repr=False)
    per_seed_mean_returns: dict[int, float] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "mean_return": self.mean_return,
            "std_return": self.std_return,
            "min_return": self.min_return,
            "max_return": self.max_return,
            "mean_length": self.mean_length,
            "std_length": self.std_length,
            "success_rate": self.success_rate,
            "per_seed_mean_returns": dict(self.per_seed_mean_returns),
        }


def _unpack_reset(reset_out: Any) -> Any:
    if isinstance(reset_out, tuple) and len(reset_out) == 2:
        return reset_out[0]
    if hasattr(reset_out, "observation"):
        return reset_out.observation
    return reset_out


def _unpack_step(step_out: Any) -> tuple[Any, float, bool, bool]:
    if hasattr(step_out, "observation"):
        return (
            step_out.observation,
            float(step_out.reward),
            bool(step_out.terminated),
            bool(step_out.truncated),
        )
    obs, reward, terminated, truncated, _ = step_out
    return obs, float(reward), bool(terminated), bool(truncated)


def evaluate_policy(
    agent: Any,
    env_or_factory: Environment | Callable[[], Environment],
    config: EvalConfig | None = None,
) -> EvalMetrics:
    """Evaluate `agent.predict` without mutating Q-tables or visit counts."""
    cfg = config or EvalConfig()
    seed_list: list[int | None] = list(cfg.seeds) if cfg.seeds is not None else [None]

    all_returns: list[float] = []
    all_lengths: list[int] = []
    per_seed_means: dict[int, float] = {}

    for seed_idx, seed in enumerate(seed_list):
        env = env_or_factory() if callable(env_or_factory) else env_or_factory
        seed_returns: list[float] = []

        for ep in range(cfg.episodes):
            ep_seed = None if seed is None else int(seed) + ep
            obs = _unpack_reset(env.reset(seed=ep_seed))
            ep_ret = 0.0
            ep_len = 0

            for _ in range(cfg.max_steps):
                action = agent.predict(obs, deterministic=cfg.deterministic)
                obs, reward, terminated, truncated = _unpack_step(env.step(action))
                ep_ret += reward
                ep_len += 1
                if terminated or truncated:
                    break

            all_returns.append(ep_ret)
            all_lengths.append(ep_len)
            seed_returns.append(ep_ret)

        if seed is not None:
            per_seed_means[int(seed)] = float(np.mean(seed_returns))
        elif len(seed_list) > 1:
            per_seed_means[seed_idx] = float(np.mean(seed_returns))

    ret_arr = np.asarray(all_returns, dtype=np.float64)
    len_arr = np.asarray(all_lengths, dtype=np.int64)

    success_rate: float | None = None
    if cfg.success_threshold is not None:
        success_rate = float(np.mean(ret_arr >= cfg.success_threshold))

    return EvalMetrics(
        mean_return=float(np.mean(ret_arr)),
        std_return=float(np.std(ret_arr)),
        min_return=float(np.min(ret_arr)),
        max_return=float(np.max(ret_arr)),
        mean_length=float(np.mean(len_arr)),
        std_length=float(np.std(len_arr)),
        success_rate=success_rate,
        episode_returns=ret_arr,
        episode_lengths=len_arr,
        per_seed_mean_returns=per_seed_means,
    )
