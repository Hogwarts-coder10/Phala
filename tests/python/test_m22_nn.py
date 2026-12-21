# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 V SS Karthik

from __future__ import annotations

import numpy as np
import pytest

from phala import nn


def test_tensor_zero_copy_numpy_views() -> None:
    arr = np.array([[1.0, -2.0], [3.0, 4.0]], dtype=np.float64)
    t = nn.Tensor.from_numpy(arr, requires_grad=True)
    view = t.numpy()
    assert not view.flags.owndata
    assert np.allclose(view, arr)

    loss = nn.mean(nn.mul(t, t))
    loss.backward()
    grad = t.grad_numpy()
    assert not grad.flags.owndata
    assert np.allclose(grad, 2.0 * arr / arr.size)


def test_mlp_xor_and_target_sync() -> None:
    net = nn.MLP([2, 8, 1], hidden_activation=nn.Activation.Tanh, seed=42)
    target = nn.MLP([2, 8, 1], hidden_activation=nn.Activation.Tanh, seed=99)
    opt = nn.Adam(net.parameters(), lr=0.05)

    x = nn.Tensor.from_numpy(np.array([[0, 0], [0, 1], [1, 0], [1, 1]], dtype=np.float64))
    y = nn.Tensor.from_numpy(np.array([[0], [1], [1], [0]], dtype=np.float64))

    loss_val = 1.0
    for _ in range(300):
        opt.zero_grad()
        pred = net.forward(x)
        loss = nn.mse_loss(pred, y)
        loss_val = loss.item()
        loss.backward()
        opt.step()

    assert loss_val < 1e-3

    target.soft_update_from(net, 0.5)
    target.hard_update_from(net)
    for p_net, p_tgt in zip(net.parameters(), target.parameters()):
        assert np.allclose(p_net.numpy(), p_tgt.numpy())


def test_rl_ops_log_softmax_gather_detach() -> None:
    logits = nn.Tensor.from_numpy(
        np.array([[1.0, 2.0, -0.5], [0.3, -1.2, 0.8]], dtype=np.float64),
        requires_grad=True,
    )
    lsm = nn.log_softmax(logits)
    assert np.allclose(np.sum(np.exp(lsm.numpy()), axis=1), [1.0, 1.0])

    chosen = nn.gather(lsm, [1, 2])
    loss = nn.mean(nn.detach(chosen))
    assert not loss.requires_grad
