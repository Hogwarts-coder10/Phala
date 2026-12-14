from __future__ import annotations

import numpy as np
from numpy.typing import ArrayLike, NDArray

from phala import _core
from phala.policies.base import BasePolicy, PolicySchedule


def _to_cpp_schedule(sched: PolicySchedule) -> _core.CppParameterSchedule:
    mode = (
        _core.CppPolicyDecayMode.Linear
        if sched.mode == "linear"
        else _core.CppPolicyDecayMode.Exponential
    )
    return _core.CppParameterSchedule(
        initial=sched.initial,
        minimum=sched.minimum,
        decay_rate=sched.decay_rate,
        mode=mode,
        decay_steps=sched.decay_steps,
    )


def _as_q_list(q_values: ArrayLike) -> list[float]:
    arr = np.asarray(q_values, dtype=np.float64)
    if arr.ndim != 1:
        raise ValueError(f"Expected 1D q_values array, got shape {arr.shape}")
    return arr.tolist()


class _CppPolicyWrapper(BasePolicy):
    """Wraps a C++20 phala::policies::Policy instance for zero-overhead agent binding."""

    def __init__(self, cpp_policy: _core.CppPolicy) -> None:
        self._cpp = cpp_policy

    @property
    def _cpp_policy(self) -> _core.CppPolicy:
        return self._cpp

    @property
    def num_actions(self) -> int:
        return int(self._cpp.num_actions)

    @property
    def episode_count(self) -> int:
        return int(self._cpp.episode_count)

    def select_action(self, q_values: ArrayLike) -> int:
        return int(self._cpp.select_action(_as_q_list(q_values)))

    def action_probs(self, q_values: ArrayLike) -> NDArray[np.float64]:
        return np.asarray(
            self._cpp.action_probs(_as_q_list(q_values)), dtype=np.float64
        )

    def on_episode_end(self) -> None:
        self._cpp.on_episode_end()

    def seed(self, new_seed: int) -> None:
        self._cpp.seed(int(new_seed))

    def reset(self) -> None:
        self._cpp.reset()


class RandomPolicy(_CppPolicyWrapper):
    def __init__(self, num_actions: int, seed: int | None = None) -> None:
        s = _core.CppRng.default_seed() if seed is None else int(seed)
        super().__init__(_core.CppRandomPolicy(int(num_actions), s))


class GreedyPolicy(_CppPolicyWrapper):
    def __init__(self, num_actions: int, seed: int | None = None) -> None:
        s = _core.CppRng.default_seed() if seed is None else int(seed)
        super().__init__(_core.CppGreedyPolicy(int(num_actions), s))


class EpsilonGreedyPolicy(_CppPolicyWrapper):
    def __init__(
        self,
        num_actions: int,
        epsilon: float = 0.1,
        schedule: PolicySchedule | None = None,
        seed: int | None = None,
    ) -> None:
        s = _core.CppRng.default_seed() if seed is None else int(seed)
        if schedule is not None:
            cpp_pol = _core.CppEpsilonGreedyPolicy(
                int(num_actions), _to_cpp_schedule(schedule), s
            )
        else:
            cpp_pol = _core.CppEpsilonGreedyPolicy(
                int(num_actions), float(epsilon), s
            )
        super().__init__(cpp_pol)

    @property
    def epsilon(self) -> float:
        return float(self._cpp.epsilon)


class SoftmaxPolicy(_CppPolicyWrapper):
    def __init__(
        self,
        num_actions: int,
        temperature: float = 1.0,
        schedule: PolicySchedule | None = None,
        seed: int | None = None,
    ) -> None:
        s = _core.CppRng.default_seed() if seed is None else int(seed)
        if schedule is not None:
            cpp_pol = _core.CppSoftmaxPolicy(
                int(num_actions), _to_cpp_schedule(schedule), s
            )
        else:
            cpp_pol = _core.CppSoftmaxPolicy(
                int(num_actions), float(temperature), s
            )
        super().__init__(cpp_pol)

    @property
    def temperature(self) -> float:
        return float(self._cpp.temperature)
