// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 V SS Karthik

#pragma once

#include <cstddef>
#include <functional>
#include <memory>
#include <string>
#include <vector>

namespace phala::nn {

using Scalar = double;

class Tensor {
public:
  struct Node {
    std::vector<std::size_t> shape;
    std::vector<Scalar> data;
    std::vector<Scalar> grad;
    bool requires_grad{false};
    std::vector<std::shared_ptr<Node>> parents;
    std::function<void()> backward_fn;
  };

  Tensor() = default;
  Tensor(std::vector<std::size_t> shape, bool requires_grad = false);
  Tensor(std::vector<std::size_t> shape, std::vector<Scalar> data,
         bool requires_grad = false);

  static Tensor zeros(std::vector<std::size_t> shape,
                      bool requires_grad = false);
  static Tensor ones(std::vector<std::size_t> shape,
                     bool requires_grad = false);
  static Tensor scalar(Scalar value, bool requires_grad = false);

  // Metadata
  [[nodiscard]] const std::vector<std::size_t> &shape() const noexcept;
  [[nodiscard]] std::size_t ndim() const noexcept;
  [[nodiscard]] std::size_t size() const noexcept;
  [[nodiscard]] std::size_t rows() const;
  [[nodiscard]] std::size_t cols() const;
  [[nodiscard]] bool requires_grad() const noexcept;
  [[nodiscard]] bool valid() const noexcept { return node_ != nullptr; }

  // Raw buffer access (for zero-copy nanobind views & optimizers)
  [[nodiscard]] std::vector<Scalar> &data();
  [[nodiscard]] const std::vector<Scalar> &data() const;
  [[nodiscard]] std::vector<Scalar> &grad();
  [[nodiscard]] const std::vector<Scalar> &grad() const;

  [[nodiscard]] Scalar item() const;
  [[nodiscard]] Scalar &at(std::size_t i);
  [[nodiscard]] Scalar at(std::size_t i) const;
  [[nodiscard]] Scalar &at(std::size_t r, std::size_t c);
  [[nodiscard]] Scalar at(std::size_t r, std::size_t c) const;

  // Autograd control
  void zero_grad();
  void backward();
  void detach_graph();

  [[nodiscard]] std::shared_ptr<Node> node() const noexcept { return node_; }

private:
  explicit Tensor(std::shared_ptr<Node> node) : node_(std::move(node)) {}
  std::shared_ptr<Node> node_;
};

// Elementwise & linear algebra ops
[[nodiscard]] Tensor add(const Tensor &a, const Tensor &b);
[[nodiscard]] Tensor add_bias(const Tensor &x,
                              const Tensor &bias); // (N, D) + (D,)
[[nodiscard]] Tensor sub(const Tensor &a, const Tensor &b);
[[nodiscard]] Tensor mul(const Tensor &a, const Tensor &b);
[[nodiscard]] Tensor matmul(const Tensor &a,
                            const Tensor &b); // (M, K) @ (K, N)

// Activations
[[nodiscard]] Tensor relu(const Tensor &x);
[[nodiscard]] Tensor tanh_act(const Tensor &x);
[[nodiscard]] Tensor leaky_relu(const Tensor &x, Scalar negative_slope = 0.01);
[[nodiscard]] Tensor gelu(const Tensor &x);
[[nodiscard]] Tensor
softmax(const Tensor &x); // row-wise for 2D (N, D), full vector for 1D (D,)

// Reductions & losses
[[nodiscard]] Tensor sum(const Tensor &x);
[[nodiscard]] Tensor mean(const Tensor &x);
[[nodiscard]] Tensor mse_loss(const Tensor &pred, const Tensor &target);
[[nodiscard]] Tensor huber_loss(const Tensor &pred, const Tensor &target,
                                Scalar delta = 1.0);

// RL-Specific Autograd ops
[[nodiscard]] Tensor detach(const Tensor &x);
[[nodiscard]] Tensor exp_op(const Tensor &x);
[[nodiscard]] Tensor log_op(const Tensor &x);
[[nodiscard]] Tensor clamp(const Tensor &x, Scalar min_val, Scalar max_val);
[[nodiscard]] Tensor
log_softmax(const Tensor &x); // row-wise for 2D (N, D), full for 1D (D,)
[[nodiscard]] Tensor
gather(const Tensor &x,
       const std::vector<std::size_t> &indices); // (N, A) -> (N,)

// M24 Dueling DQN & PER weighted losses
[[nodiscard]] Tensor
dueling_combine(const Tensor &value,
                const Tensor &advantage); // (N, 1), (N, A) -> (N, A)

[[nodiscard]] Tensor weighted_mse_loss(const Tensor &pred, const Tensor &target,
                                       const Tensor &weights);

[[nodiscard]] Tensor weighted_huber_loss(const Tensor &pred,
                                         const Tensor &target,
                                         const Tensor &weights,
                                         Scalar delta = 1.0);

} // namespace phala::nn
