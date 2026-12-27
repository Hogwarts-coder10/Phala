# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 V SS Karthik

"""HARD: Use phala.nn on its own to classify two interleaved spirals."""
import numpy as np
from phala import nn

rng = np.random.default_rng(0)
N = 150
t = np.sqrt(rng.random(N)) * 3 * np.pi
arm = np.stack([t * np.cos(t), t * np.sin(t)], axis=1) / (3 * np.pi)
X = np.ascontiguousarray(np.vstack([arm, -arm]) + rng.normal(0, 0.02, (2 * N, 2)))
y = np.array([0] * N + [1] * N)

x_t = nn.Tensor.from_numpy(X)
net = nn.MLP([2, 64, 64, 2], hidden_activation=nn.Activation.Tanh, seed=0)
opt = nn.Adam(net.parameters(), lr=0.01)

for step in range(1, 1501):
    opt.zero_grad()
    log_probs = nn.log_softmax(net.forward(x_t))
    picked = nn.gather(log_probs, y.tolist())
    # cross-entropy = -mean(picked); the minus sign is a multiply by -1
    loss = nn.mean(nn.mul(picked, nn.Tensor.from_numpy(np.full(picked.shape, -1.0))))
    loss.backward()
    opt.step()
    if step % 300 == 0:
        acc = np.mean(np.argmax(net.forward(x_t).numpy(), axis=1) == y)
        print(f"step {step:4d}  loss {loss.item():.4f}  accuracy {acc:.3f}")
