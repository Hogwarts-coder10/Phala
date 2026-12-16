# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 V SS Karthik

from __future__ import annotations

import time
from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Any

import numpy as np
import numpy.typing as npt

from phala.env.base import Environment
from phala.evaluation.evaluator import EvalMetrics
from phala.training.callbacks import (
    Callback, CheckpointCallback, EarlyStoppingCallback, EvalCallback 
)


@dataclass(frozen=True)
class TrainerConfig:
    """Configuration for orchestrated agent training."""

    total_episodes: int = 500
    max_steps_per_episode: int = 1000
    chunk_size: int = 50

    def __post_init__(self) -> None:
        if self.total_episodes <= 0:
            raise ValueError("total_episodes must be > 0")
        if self.max_steps_per_episode <= 0:
            raise ValueError("max_steps_per_episode must be > 0")
        if self.chunk_size <= 0:
            raise ValueError("chunk_size must be > 0")


@dataclass(frozen=True)
class TrainResult:
    """Structured outcome returned by `Trainer.train`."""

    episodes_completed: int
    total_steps: int
    elapsed_seconds: float
    steps_per_second: float
    stopped_early: bool
    episode_returns: npt.NDArray[np.float64] = field(repr=False)
    episode_lengths: npt.NDArray[np.int64] = field(repr=False)
    evaluations: list[tuple[int, EvalMetrics]] = field(default_factory=list)


class Trainer:
    """Orchestrates training while preserving native C++20 batch rollout throughput."""

    def __init__(
        self,
        config: TrainerConfig | None = None,
        callbacks: Sequence[Callback] | None = None,
    ) -> None:
        self.config = config or TrainerConfig()
        self.callbacks: list[Callback] = list(callbacks) if callbacks else []

    def _effective_chunk_size(self) -> int:
        chunk = min(self.config.chunk_size, self.config.total_episodes)
        for cb in self.callbacks:
            if getattr(cb, "requires_per_episode_hook", False):
                return 1
            if isinstance(cb, EvalCallback):
                chunk = min(chunk, cb.eval_every)
            elif isinstance(cb, CheckpointCallback):
                chunk = min(chunk, cb.save_every)
            elif isinstance(cb, EarlyStoppingCallback):
                chunk = min(chunk, cb.window)
        return max(1, chunk)

    def train(self, agent: Any, env: Environment) -> TrainResult:
        """Train `agent` on `env`, dispatching chunked C++ `.fit()` batches between hooks."""
        for cb in self.callbacks:
            cb.on_train_begin(self, agent)

        start_time = time.perf_counter()
        episodes_done = 0
        stopped_early = False
        chunk_size = self._effective_chunk_size()

        while episodes_done < self.config.total_episodes:
            batch = min(chunk_size, self.config.total_episodes - episodes_done)
            agent.fit(
                env,
                episodes=batch,
                max_steps_per_episode=self.config.max_steps_per_episode,
            )
            episodes_done += batch

            hist = agent.history
            if batch == 1 and len(hist["episode_returns"]) > 0:
                last_ret = float(hist["episode_returns"][-1])
                last_len = int(hist["episode_lengths"][-1])
                for cb in self.callbacks:
                    if cb.on_episode_end(self, agent, episodes_done - 1, last_ret, last_len) is False:
                        stopped_early = True

            for cb in self.callbacks:
                if cb.on_chunk_end(self, agent, episodes_done) is False:
                    stopped_early = True

            if stopped_early:
                break

        for cb in self.callbacks:
            cb.on_train_end(self, agent)

        elapsed = max(time.perf_counter() - start_time, 1e-9)
        final_hist = agent.history
        returns = np.asarray(final_hist["episode_returns"], dtype=np.float64)
        lengths = np.asarray(final_hist["episode_lengths"], dtype=np.int64)
        total_steps = int(np.sum(lengths))

        eval_records: list[tuple[int, EvalMetrics]] = []
        for cb in self.callbacks:
            if isinstance(cb, EvalCallback):
                eval_records.extend(cb.evaluations)

        return TrainResult(
            episodes_completed=episodes_done,
            total_steps=total_steps,
            elapsed_seconds=float(elapsed),
            steps_per_second=float(total_steps / elapsed),
            stopped_early=stopped_early,
            episode_returns=returns,
            episode_lengths=lengths,
            evaluations=eval_records,
        )
