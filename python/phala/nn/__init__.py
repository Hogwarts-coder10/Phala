# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 V SS Karthik

"""Standalone C++20 tensor and reverse-mode autograd core (`phala.nn`)."""

from phala._core import nn as _nn

Activation = _nn.Activation
Tensor = _nn.Tensor
Linear = _nn.Linear
MLP = _nn.MLP
SGD = _nn.SGD
Adam = _nn.Adam

add = _nn.add
add_bias = _nn.add_bias
sub = _nn.sub
mul = _nn.mul
matmul = _nn.matmul
relu = _nn.relu
leaky_relu = _nn.leaky_relu
gelu = _nn.gelu
tanh = _nn.tanh
softmax = _nn.softmax
sum = _nn.sum
mean = _nn.mean
mse_loss = _nn.mse_loss
huber_loss = _nn.huber_loss

detach = _nn.detach
exp = _nn.exp
log = _nn.log
clamp = _nn.clamp
log_softmax = _nn.log_softmax
gather = _nn.gather
clip_grad_norm = _nn.clip_grad_norm
dueling_combine = _nn.dueling_combine
weighted_mse_loss = _nn.weighted_mse_loss
weighted_huber_loss = _nn.weighted_huber_loss

__all__ = [
    "Activation",
    "Tensor",
    "Linear",
    "MLP",
    "SGD",
    "Adam",
    "add",
    "add_bias",
    "sub",
    "mul",
    "matmul",
    "relu",
    "leaky_relu",
    "gelu",
    "tanh",
    "softmax",
    "sum",
    "mean",
    "mse_loss",
    "huber_loss",
    "detach",
    "exp",
    "log",
    "clamp",
    "log_softmax",
    "gather",
    "clip_grad_norm",
    "dueling_combine",
    "weighted_mse_loss",
    "weighted_huber_loss"
]
