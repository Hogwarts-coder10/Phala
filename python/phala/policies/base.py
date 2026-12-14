from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Any, Literal

import numpy as np
from numpy.typing import ArrayLike, NDArray


@dataclass(frozen=True)
class PolicySchedule:
    """Exploration parameter schedule (epsilon or temperature) across episodes."""

    initial: float = 1.0
    minimum: float = 0.05
    decay_rate: float = 0.995
    mode: Literal["exponential", "linear"] = "exponential"
    decay_steps: int = 1000

    def value_at(self, episode: int) -> float:
        if episode <= 0:
            return float(self.initial)
        if self.mode == "linear":
            frac = min(1.0, float(episode) / float(self.decay_steps))
            return float(self.initial - frac * (self.initial - self.minimum))
        decayed = float(self.initial) * (float(self.decay_rate) ** float(episode))
        return max(float(self.minimum), decayed)


class BasePolicy(ABC):
    """Abstract base class for Phala discrete action-selection policies."""

    @property
    @abstractmethod
    def num_actions(self) -> int: ...

    @abstractmethod
    def select_action(self, q_values: ArrayLike) -> int: ...

    @abstractmethod
    def action_probs(self, q_values: ArrayLike) -> NDArray[np.float64]: ...

    @abstractmethod
    def on_episode_end(self) -> None: ...

    @abstractmethod
    def seed(self, new_seed: int) -> None: ...

    @abstractmethod
    def reset(self) -> None: ...

    def explain(self, q_values: ArrayLike) -> dict[str, Any]:
        q_arr = np.asarray(q_values, dtype=np.float64)
        probs = self.action_probs(q_arr)
        nz = probs[probs > 1e-15]
        entropy = float(-np.sum(nz * np.log(nz))) if nz.size > 0 else 0.0
        best_action = int(np.argmax(q_arr))
        return {
            "policy": self.__class__.__name__,
            "num_actions": self.num_actions,
            "greedy_action": best_action,
            "action_probs": probs,
            "entropy": max(0.0, entropy),
        }
