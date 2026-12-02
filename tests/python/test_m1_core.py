# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 V SS Karthik

import math
import numpy as np
import pytest

from phala.core import (
    CppRng,
    DiscreteTransition,
    SeedManager,
    StepFlags,
    StepResult,
    Transition,
    validate_discount_factor,
    validate_finite,
    validate_in_range,
    validate_probability,
    validate_probability_distribution,
    validate_seed,
    validate_shape,
)


def test_step_result_and_transition_done_property() -> None:
    r_ongoing = StepResult(observation=0, reward=1.0, terminated=False, truncated=False)
    assert not r_ongoing.done

    r_term = StepResult(observation=1, reward=0.0, terminated=True, truncated=False)
    assert r_term.done

    r_trunc = StepResult(observation=2, reward=0.0, terminated=False, truncated=True)
    assert r_trunc.done

    tr = Transition(
        state=np.array([0.0, 1.0]),
        action=1,
        reward=-0.5,
        next_state=np.array([0.5, 0.5]),
        terminated=False,
        truncated=True,
    )
    assert tr.done


def test_cpp_step_flags_and_discrete_transition_bindings() -> None:
    flags = StepFlags(terminated=True, truncated=False)
    assert flags.terminated is True
    assert flags.truncated is False
    assert flags.done is True
    assert "terminated=True" in repr(flags)

    tr = DiscreteTransition(state=0, action=2, reward=1.25, next_state=3, flags=flags)
    assert tr.state == 0
    assert tr.action == 2
    assert tr.reward == pytest.approx(1.25)
    assert tr.next_state == 3
    assert tr.done is True


def test_validation_helpers() -> None:
    assert validate_seed(0) == 0
    assert validate_seed(42) == 42
    assert validate_seed(None) is None

    with pytest.raises(TypeError):
        validate_seed(True)  # bool must be rejected even though bool subclasses int
    with pytest.raises(ValueError):
        validate_seed(-1)
    with pytest.raises(ValueError):
        validate_seed(1 << 64)

    with pytest.raises(ValueError):
        validate_finite(math.nan)
    with pytest.raises(ValueError):
        validate_finite(math.inf)

    assert validate_probability(0.0) == 0.0
    assert validate_probability(1.0) == 1.0
    with pytest.raises(ValueError):
        validate_probability(-0.01)
    with pytest.raises(ValueError):
        validate_probability(1.01)

    assert validate_discount_factor(0.99) == pytest.approx(0.99)
    with pytest.raises(ValueError):
        validate_discount_factor(-0.1)

    probs = validate_probability_distribution([0.25, 0.25, 0.5])
    assert probs.shape == (3,)
    with pytest.raises(ValueError):
        validate_probability_distribution([0.2, 0.2, 0.2])

    arr = np.zeros((4, 3))
    validate_shape(arr, (None, 3))
    with pytest.raises(ValueError):
        validate_shape(arr, (4, 2))


def test_seed_manager_stream_independence() -> None:
    sm1 = SeedManager(2026)
    sm2 = SeedManager(2026)

    env1 = sm1.stream("env")
    agent1 = sm1.stream("agent")

    env2 = sm2.stream("env")
    agent2 = sm2.stream("agent")

    # Advance env1 heavily; agent1 must stay identical to agent2
    _ = env1.normal(size=500)
    np.testing.assert_array_equal(agent1.random(16), agent2.random(16))
    assert not np.allclose(env2.random(8), agent2.random(8))


def test_cpp_rng_bridge_and_spawn() -> None:
    sm1 = SeedManager(777)
    sm2 = SeedManager(777)

    cpp_env1 = sm1.cpp_rng("env")
    cpp_agent1 = sm1.cpp_rng("agent")

    cpp_env2 = sm2.cpp_rng("env")
    cpp_agent2 = sm2.cpp_rng("agent")

    for _ in range(100):
        cpp_env1.next_u64()

    assert [cpp_agent1.next_u64() for _ in range(10)] == [
        cpp_agent2.next_u64() for _ in range(10)
    ]

    child_a = cpp_env2.spawn()
    child_b = cpp_env2.spawn()
    assert child_a.next_u64() != child_b.next_u64()
    assert CppRng(123).uniform_int(0, 10) == CppRng(123).uniform_int(0, 10)
