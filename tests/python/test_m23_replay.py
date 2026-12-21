# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 V SS Karthik

from __future__ import annotations

import numpy as np

from phala.replay import PrioritizedReplayBuffer, ReplayBuffer


def test_replay_buffer_numpy_views_and_flags() -> None:
    buf = ReplayBuffer(capacity=4, state_dim=2, seed=42)
    buf.push([0.0, 1.0], 0, 1.0, [1.0, 2.0], terminated=False, truncated=False)
    buf.push([1.0, 2.0], 1, 2.0, [2.0, 3.0], terminated=False, truncated=True)
    buf.push([2.0, 3.0], 2, 3.0, [3.0, 4.0], terminated=True, truncated=False)

    assert len(buf) == 3
    assert not buf.full

    batch = buf.sample(3)
    assert batch.states.shape == (3, 2)
    assert batch.next_states.shape == (3, 2)
    assert batch.actions.shape == (3,)
    assert batch.rewards.shape == (3,)
    assert batch.terminated.shape == (3,)
    assert batch.truncated.shape == (3,)
    assert not batch.states.flags.owndata

    for i, action in enumerate(batch.actions):
        if action == 1:
            assert batch.terminated[i] == 0
            assert batch.truncated[i] == 1
        elif action == 2:
            assert batch.terminated[i] == 1
            assert batch.truncated[i] == 0


def test_replay_buffer_wrap_and_determinism() -> None:
    a = ReplayBuffer(capacity=3, state_dim=2, seed=123)
    b = ReplayBuffer(capacity=3, state_dim=2, seed=123)
    for i in range(5):
        a.push([float(i), 0.0], i, float(i), [0.0, float(i)], False, False)
        b.push([float(i), 0.0], i, float(i), [0.0, float(i)], False, False)

    assert a.full and len(a) == 3
    ba = a.sample(3)
    bb = b.sample(3)
    assert np.array_equal(ba.actions, bb.actions)
    assert np.allclose(ba.rewards, bb.rewards)


def test_prioritized_replay_weights_and_beta() -> None:
    buf = PrioritizedReplayBuffer(capacity=8, state_dim=2, alpha=0.6, beta=0.4, seed=7)
    for i in range(4):
        buf.push([float(i), 1.0], i, 0.5, [0.0, 0.0], False, False)

    buf.update_priorities([0, 1, 2, 3], [0.01, 0.01, 0.01, 50.0])
    assert buf.max_priority >= 50.0

    batch = buf.sample(4)
    assert batch.transitions.states.shape == (4, 2)
    assert batch.indices.shape == (4,)
    assert batch.weights.shape == (4,)
    assert np.all(batch.weights > 0.0)
    assert np.all(batch.weights <= 1.0 + 1e-12)
    assert np.isclose(np.max(batch.weights), 1.0)

    assert np.isclose(buf.beta, 0.4)
    buf.set_beta(0.9)
    assert np.isclose(buf.beta, 0.9)

