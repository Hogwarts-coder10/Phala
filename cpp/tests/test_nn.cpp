// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 V SS Karthik

// finite-difference gradient verification

#include <gtest/gtest.h>

#include <cmath>
#include <functional>

#include "phala/nn/layers.hpp"
#include "phala/nn/optim.hpp"
#include "phala/nn/tensor.hpp"

using phala::nn::Scalar;
using phala::nn::Tensor;

namespace {

void check_grad(Tensor &param, const std::function<Tensor()> &forward,
                Scalar eps = 1e-6, Scalar tol = 1e-6) {
  param.zero_grad();
  Tensor loss = forward();
  loss.backward();
  const std::vector<Scalar> analytic = param.grad();

  for (std::size_t i = 0; i < param.size(); ++i) {
    const Scalar orig = param.data()[i];

    param.data()[i] = orig + eps;
    const Scalar lp = forward().item();

    param.data()[i] = orig - eps;
    const Scalar lm = forward().item();

    param.data()[i] = orig;

    const Scalar numeric = (lp - lm) / (2.0 * eps);
    EXPECT_NEAR(analytic[i], numeric, tol)
        << "Gradient mismatch at index " << i;
  }
}

} // namespace

TEST(TensorAutogradTest, MatmulAndBiasGradCheck) {
  Tensor x({2, 3}, {0.5, -1.2, 0.7, 1.1, 0.3, -0.4}, true);
  Tensor w({3, 2}, {0.2, -0.5, 0.8, 0.1, -0.3, 0.6}, true);
  Tensor b({2}, {0.1, -0.2}, true);
  Tensor target({2, 2}, {0.5, 0.2, -0.3, 0.9}, false);

  auto loss_fn = [&]() {
    Tensor y = phala::nn::add_bias(phala::nn::matmul(x, w), b);
    return phala::nn::mse_loss(phala::nn::tanh_act(y), target);
  };

  check_grad(x, loss_fn);
  check_grad(w, loss_fn);
  check_grad(b, loss_fn);
}

TEST(TensorAutogradTest, ReLUAndHuberLossGradCheck) {
  // Avoid exact 0.0 kink for finite-difference stability
  Tensor pred({2, 2}, {0.4, -0.3, 1.8, -2.5}, true);
  Tensor target({2, 2}, {0.1, 0.2, -0.1, 0.5}, false);

  auto loss_fn = [&]() {
    return phala::nn::huber_loss(phala::nn::relu(pred), target, 1.0);
  };

  check_grad(pred, loss_fn);
}

TEST(TensorAutogradTest, SharedNodeAccumulatesGradients) {
  Tensor x({3}, {1.0, -2.0, 3.0}, true);
  Tensor y =
      phala::nn::add(x, phala::nn::mul(x, x)); // x + x^2 -> grad = 1 + 2x
  Tensor s = phala::nn::sum(y);
  s.backward();

  EXPECT_NEAR(x.grad()[0], 3.0, 1e-12);
  EXPECT_NEAR(x.grad()[1], -3.0, 1e-12);
  EXPECT_NEAR(x.grad()[2], 7.0, 1e-12);
}

TEST(NNLayersAndOptimTest, MLPSolvesXORWithAdam) {
  using phala::nn::Activation;
  using phala::nn::Adam;
  using phala::nn::MLP;

  MLP net({2, 8, 1}, Activation::Tanh, Activation::None, 42);
  Adam opt(net.parameters(), 0.05);

  Tensor x({4, 2}, {0.0, 0.0, 0.0, 1.0, 1.0, 0.0, 1.0, 1.0}, false);
  Tensor y({4, 1}, {0.0, 1.0, 1.0, 0.0}, false);

  Scalar final_loss = 1.0;
  for (int step = 0; step < 300; ++step) {
    opt.zero_grad();
    Tensor pred = net.forward(x);
    Tensor loss = phala::nn::mse_loss(pred, y);
    final_loss = loss.item();
    loss.backward();
    opt.step();
  }

  EXPECT_LT(final_loss, 1e-3);
}

TEST(NNLayersAndOptimTest, SoftAndHardTargetUpdate) {
  using phala::nn::Activation;
  using phala::nn::MLP;

  MLP online({2, 4, 1}, Activation::ReLU, Activation::None, 1);
  MLP target({2, 4, 1}, Activation::ReLU, Activation::None, 99);

  const Scalar w_online = online.layers()[0].weight().data()[0];
  const Scalar w_target_before = target.layers()[0].weight().data()[0];

  target.soft_update_from(online, 0.25);
  const Scalar expected = 0.75 * w_target_before + 0.25 * w_online;
  EXPECT_NEAR(target.layers()[0].weight().data()[0], expected, 1e-12);

  target.hard_update_from(online);
  EXPECT_NEAR(target.layers()[0].weight().data()[0], w_online, 1e-12);
}

TEST(NNLayersAndOptimTest, GradientClippingBoundsGlobalNorm) {
  Tensor p({2}, {0.0, 0.0}, true);
  p.grad() = {3.0, 4.0}; // L2 norm = 5.0

  const Scalar orig_norm = phala::nn::clip_grad_norm({p}, 2.5);
  EXPECT_NEAR(orig_norm, 5.0, 1e-12);
  EXPECT_NEAR(p.grad()[0], 1.5, 1e-9);
  EXPECT_NEAR(p.grad()[1], 2.0, 1e-9);
}

TEST(TensorAutogradTest, LeakyReLUAndGeLUGradCheck) {
  Tensor x({2, 3}, {0.8, -1.5, 0.3, -0.4, 1.2, -0.9}, true);
  Tensor target({2, 3}, {0.2, -0.1, 0.5, 0.0, 0.7, -0.3}, false);

  check_grad(x, [&]() {
    return phala::nn::mse_loss(phala::nn::leaky_relu(x, 0.1), target);
  });
  check_grad(x,
             [&]() { return phala::nn::mse_loss(phala::nn::gelu(x), target); });
}

TEST(TensorAutogradTest, SoftmaxRowWiseAndGradCheck) {
  Tensor logits({2, 3}, {1.0, 2.0, -0.5, 0.3, -1.2, 0.8}, true);
  Tensor target({2, 3}, {0.1, 0.8, 0.1, 0.2, 0.1, 0.7}, false);

  Tensor probs = phala::nn::softmax(logits);
  EXPECT_NEAR(probs.at(0, 0) + probs.at(0, 1) + probs.at(0, 2), 1.0, 1e-12);
  EXPECT_NEAR(probs.at(1, 0) + probs.at(1, 1) + probs.at(1, 2), 1.0, 1e-12);

  check_grad(logits, [&]() {
    return phala::nn::mse_loss(phala::nn::softmax(logits), target);
  });
}

TEST(TensorAutogradTest, LogExpClampGradCheck) {
  Tensor x({3}, {0.5, 1.2, 2.0}, true);

  check_grad(x, [&]() { return phala::nn::sum(phala::nn::exp_op(x)); });
  check_grad(x, [&]() { return phala::nn::sum(phala::nn::log_op(x)); });
  check_grad(x,
             [&]() { return phala::nn::sum(phala::nn::clamp(x, 0.8, 1.5)); });
}

TEST(TensorAutogradTest, LogSoftmaxAndGatherGradCheck) {
  Tensor logits({2, 3}, {1.0, 2.0, -0.5, 0.3, -1.2, 0.8}, true);
  const std::vector<std::size_t> actions{1, 2};

  Tensor lsm = phala::nn::log_softmax(logits);
  // exp(log_softmax) sums to 1 per row
  EXPECT_NEAR(std::exp(lsm.at(0, 0)) + std::exp(lsm.at(0, 1)) +
                  std::exp(lsm.at(0, 2)),
              1.0, 1e-12);
  EXPECT_NEAR(std::exp(lsm.at(1, 0)) + std::exp(lsm.at(1, 1)) +
                  std::exp(lsm.at(1, 2)),
              1.0, 1e-12);

  check_grad(logits, [&]() {
    Tensor chosen = phala::nn::gather(phala::nn::log_softmax(logits), actions);
    return phala::nn::mean(chosen);
  });
}

TEST(TensorAutogradTest, DetachStopsGradients) {
  Tensor x({2}, {1.5, -2.0}, true);
  Tensor target = phala::nn::detach(x);
  EXPECT_FALSE(target.requires_grad());

  Tensor loss = phala::nn::mse_loss(x, target);
  loss.backward();
  EXPECT_NEAR(x.grad()[0], 0.0, 1e-12);
  EXPECT_NEAR(x.grad()[1], 0.0, 1e-12);
}

TEST(TensorAutogradTest, DuelingCombineGradCheck) {
  Tensor value({2, 1}, {1.2, -0.7}, true);
  Tensor advantage({2, 3}, {0.4, -0.2, 0.8, -0.5, 1.1, 0.3}, true);
  Tensor target({2, 3}, {0.5, 0.0, 1.0, -0.2, 0.8, 0.1}, false);

  // Row mean of Q equals V(s)
  Tensor q = phala::nn::dueling_combine(value, advantage);
  EXPECT_NEAR((q.at(0, 0) + q.at(0, 1) + q.at(0, 2)) / 3.0, value.at(0, 0),
              1e-12);
  EXPECT_NEAR((q.at(1, 0) + q.at(1, 1) + q.at(1, 2)) / 3.0, value.at(1, 0),
              1e-12);

  auto loss_fn = [&]() {
    return phala::nn::mse_loss(phala::nn::dueling_combine(value, advantage),
                               target);
  };
  check_grad(value, loss_fn);
  check_grad(advantage, loss_fn);
}

TEST(TensorAutogradTest, WeightedLossesGradCheck) {
  Tensor pred({4}, {0.3, -1.8, 0.9, 2.4}, true);
  Tensor target({4}, {0.0, -0.2, 0.5, 0.1}, false);
  Tensor weights({4}, {1.0, 0.4, 0.7, 0.2}, false);

  check_grad(pred, [&]() {
    return phala::nn::weighted_mse_loss(pred, target, weights);
  });
  check_grad(pred, [&]() {
    return phala::nn::weighted_huber_loss(pred, target, weights, 1.0);
  });
}
