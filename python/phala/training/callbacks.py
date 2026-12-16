# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 V SS Karthik

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np

from phala.env.base import Environment
from phala.evaluation.evaluator import EvalConfig, EvalMetrics, evaluate_policy
from phala.training.experiment import _write_readonly_cpp_view, save_checkpoint


class Callback:
    """Base lifecycle hook for `Trainer`."""

    requires_per_episode_hook: bool = False

    def on_train_begin(self, trainer: Any, agent: Any) -> None:
        pass

    def on_episode_end(
        self,
        trainer: Any,
        agent: Any,
        episode: int,
        episode_return: float,
        episode_length: int,
    ) -> bool | None:
        """Return `False` to request early stop."""
        return None

    def on_chunk_end(self, trainer: Any, agent: Any, episodes_completed: int) -> bool | None:
        """Called after each C++ or Python batch chunk. Return `False` to stop early."""
        return None

    def on_train_end(self, trainer: Any, agent: Any) -> None:
        pass


class EarlyStoppingCallback(Callback):
    """Stop training when rolling mean episode return reaches `target_return`."""

    def __init__(
        self,
        target_return: float,
        window: int = 25,
        min_episodes: int = 25,
    ) -> None:
        if window <= 0:
            raise ValueError("window must be > 0")
        self.target_return = float(target_return)
        self.window = int(window)
        self.min_episodes = int(min_episodes)
        self.triggered_episode: int | None = None

    def _check(self, agent: Any, episodes_completed: int) -> bool | None:
        if episodes_completed < self.min_episodes:
            return None
        returns = agent.history["episode_returns"]
        if len(returns) < self.window:
            return None
        rolling = float(np.mean(returns[-self.window :]))
        if rolling >= self.target_return:
            self.triggered_episode = int(episodes_completed)
            return False
        return None

    def on_episode_end(
        self,
        trainer: Any,
        agent: Any,
        episode: int,
        episode_return: float,
        episode_length: int,
    ) -> bool | None:
        return self._check(agent, episode + 1)

    def on_chunk_end(self, trainer: Any, agent: Any, episodes_completed: int) -> bool | None:
        return self._check(agent, episodes_completed)


class EvalCallback(Callback):
    """Periodically evaluate deterministic policy and optionally retain best Q-table."""

    def __init__(
        self,
        eval_env: Environment | Callable[[], Environment],
        eval_every: int = 50,
        eval_config: EvalConfig | None = None,
        restore_best: bool = True,
    ) -> None:
        if eval_every <= 0:
            raise ValueError("eval_every must be > 0")
        self.eval_env = eval_env
        self.eval_every = int(eval_every)
        self.eval_config = eval_config or EvalConfig(episodes=10, deterministic=True)
        self.restore_best = bool(restore_best)

        self.evaluations: list[tuple[int, EvalMetrics]] = []
        self.best_mean_return: float = -np.inf
        self.best_q_table: np.ndarray | None = None
        self._last_eval_ep: int = 0

    def _maybe_eval(self, agent: Any, episodes_completed: int) -> None:
        if episodes_completed - self._last_eval_ep < self.eval_every:
            return
        self._last_eval_ep = episodes_completed
        metrics = evaluate_policy(agent, self.eval_env, self.eval_config)
        self.evaluations.append((episodes_completed, metrics))
        if metrics.mean_return > self.best_mean_return:
            self.best_mean_return = metrics.mean_return
            self.best_q_table = np.array(agent.q_table, copy=True)

    def on_episode_end(
        self,
        trainer: Any,
        agent: Any,
        episode: int,
        episode_return: float,
        episode_length: int,
    ) -> bool | None:
        self._maybe_eval(agent, episode + 1)
        return None

    def on_chunk_end(self, trainer: Any, agent: Any, episodes_completed: int) -> bool | None:
        self._maybe_eval(agent, episodes_completed)
        return None

    def on_train_end(self, trainer: Any, agent: Any) -> None:
        if self.restore_best and self.best_q_table is not None:
            _write_readonly_cpp_view(agent.q_table, self.best_q_table)


class CheckpointCallback(Callback):
    """Persist periodic checkpoints during training."""

    def __init__(self, save_dir: str | Path, save_every: int = 100) -> None:
        if save_every <= 0:
            raise ValueError("save_every must be > 0")
        self.save_dir = Path(save_dir)
        self.save_every = int(save_every)
        self._last_saved_ep: int = 0

    def _maybe_save(self, agent: Any, episodes_completed: int) -> None:
        if episodes_completed - self._last_saved_ep < self.save_every:
            return
        self._last_saved_ep = episodes_completed
        save_checkpoint(
            agent,
            self.save_dir / f"ep_{episodes_completed:06d}",
            metadata={"episodes_completed": episodes_completed},
        )

    def on_episode_end(
        self,
        trainer: Any,
        agent: Any,
        episode: int,
        episode_return: float,
        episode_length: int,
    ) -> bool | None:
        self._maybe_save(agent, episode + 1)
        return None

    def on_chunk_end(self, trainer: Any, agent: Any, episodes_completed: int) -> bool | None:
        self._maybe_save(agent, episodes_completed)
        return None
