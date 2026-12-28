// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 V SS Karthik

#if defined(_MSC_VER)
#define PHALA_RESTRICT __restrict
#elif defined(__GNUC__) || defined(__clang__)
#define PHALA_RESTRICT __restrict__
#else
#define PHALA_RESTRICT
#endif

#include "phala/nn/tensor.hpp"

#include <algorithm>
#include <cmath>
#include <numeric>
#include <stdexcept>
#include <unordered_set>

namespace phala::nn {

namespace {

std::size_t compute_size(const std::vector<std::size_t> &shape) {
  if (shape.empty() || shape.size() > 2) {
    throw std::invalid_argument(
        "phala::nn::Tensor supports only 1D and 2D shapes.");
  }
  std::size_t total = 1;
  for (std::size_t d : shape) {
    if (d == 0) {
      throw std::invalid_argument("phala::nn::Tensor dimensions must be > 0.");
    }
    total *= d;
  }
  return total;
}

void ensure_same_shape(const Tensor &a, const Tensor &b, const char *op) {
  if (a.shape() != b.shape()) {
    throw std::invalid_argument(std::string(op) + ": shape mismatch.");
  }
}

void ensure_valid(const Tensor &t, const char *op) {
  if (!t.valid()) {
    throw std::invalid_argument(std::string(op) + ": uninitialized tensor.");
  }
}

void topo_sort(const std::shared_ptr<Tensor::Node> &node,
               std::unordered_set<Tensor::Node *> &visited,
               std::vector<std::shared_ptr<Tensor::Node>> &order) {
  if (!node || visited.contains(node.get())) {
    return;
  }
  visited.insert(node.get());
  for (const auto &p : node->parents) {
    topo_sort(p, visited, order);
  }
  order.push_back(node);
}

} // namespace

Tensor::Tensor(std::vector<std::size_t> shape, bool requires_grad)
    : node_(std::make_shared<Node>()) {
  const std::size_t n = compute_size(shape);
  node_->shape = std::move(shape);
  node_->data.assign(n, 0.0);
  node_->grad.assign(n, 0.0);
  node_->requires_grad = requires_grad;
}

Tensor::Tensor(std::vector<std::size_t> shape, std::vector<Scalar> data,
               bool requires_grad)
    : node_(std::make_shared<Node>()) {
  const std::size_t n = compute_size(shape);
  if (data.size() != n) {
    throw std::invalid_argument(
        "phala::nn::Tensor: data size does not match shape.");
  }
  node_->shape = std::move(shape);
  node_->data = std::move(data);
  node_->grad.assign(n, 0.0);
  node_->requires_grad = requires_grad;
}

Tensor Tensor::zeros(std::vector<std::size_t> shape, bool requires_grad) {
  return Tensor(std::move(shape), requires_grad);
}

Tensor Tensor::ones(std::vector<std::size_t> shape, bool requires_grad) {
  Tensor t(std::move(shape), requires_grad);
  std::fill(t.node_->data.begin(), t.node_->data.end(), 1.0);
  return t;
}

Tensor Tensor::scalar(Scalar value, bool requires_grad) {
  return Tensor({1}, {value}, requires_grad);
}

const std::vector<std::size_t> &Tensor::shape() const noexcept {
  return node_->shape;
}

std::size_t Tensor::ndim() const noexcept { return node_->shape.size(); }

std::size_t Tensor::size() const noexcept { return node_->data.size(); }

std::size_t Tensor::rows() const {
  ensure_valid(*this, "rows");
  return (node_->shape.size() == 2) ? node_->shape[0] : 1;
}

std::size_t Tensor::cols() const {
  ensure_valid(*this, "cols");
  return (node_->shape.size() == 2) ? node_->shape[1] : node_->shape[0];
}

bool Tensor::requires_grad() const noexcept {
  return node_ && node_->requires_grad;
}

std::vector<Scalar> &Tensor::data() {
  ensure_valid(*this, "data");
  return node_->data;
}

const std::vector<Scalar> &Tensor::data() const {
  ensure_valid(*this, "data");
  return node_->data;
}

std::vector<Scalar> &Tensor::grad() {
  ensure_valid(*this, "grad");
  return node_->grad;
}

const std::vector<Scalar> &Tensor::grad() const {
  ensure_valid(*this, "grad");
  return node_->grad;
}

Scalar Tensor::item() const {
  ensure_valid(*this, "item");
  if (node_->data.size() != 1) {
    throw std::invalid_argument(
        "item(): tensor must contain exactly 1 element.");
  }
  return node_->data[0];
}

Scalar &Tensor::at(std::size_t i) { return node_->data.at(i); }

Scalar Tensor::at(std::size_t i) const { return node_->data.at(i); }

Scalar &Tensor::at(std::size_t r, std::size_t c) {
  if (node_->shape.size() != 2 || r >= node_->shape[0] ||
      c >= node_->shape[1]) {
    throw std::out_of_range("Tensor::at(r, c): index out of bounds.");
  }
  return node_->data[r * node_->shape[1] + c];
}

Scalar Tensor::at(std::size_t r, std::size_t c) const {
  if (node_->shape.size() != 2 || r >= node_->shape[0] ||
      c >= node_->shape[1]) {
    throw std::out_of_range("Tensor::at(r, c): index out of bounds.");
  }
  return node_->data[r * node_->shape[1] + c];
}

void Tensor::zero_grad() {
  ensure_valid(*this, "zero_grad");
  std::fill(node_->grad.begin(), node_->grad.end(), 0.0);
}

void Tensor::backward() {
  ensure_valid(*this, "backward");
  if (node_->data.size() != 1) {
    throw std::invalid_argument(
        "backward(): can only be called on a scalar tensor.");
  }
  std::unordered_set<Node *> visited;
  std::vector<std::shared_ptr<Node>> order;
  topo_sort(node_, visited, order);

  node_->grad[0] = 1.0;
  for (auto it = order.rbegin(); it != order.rend(); ++it) {
    if ((*it)->backward_fn) {
      (*it)->backward_fn();
    }
  }
}

void Tensor::detach_graph() {
  if (!node_)
    return;
  node_->parents.clear();
  node_->backward_fn = nullptr;
}

Tensor add(const Tensor &a, const Tensor &b) {
  ensure_valid(a, "add");
  ensure_valid(b, "add");
  ensure_same_shape(a, b, "add");

  const bool req = a.requires_grad() || b.requires_grad();
  Tensor out(a.shape(), req);
  const std::size_t n = a.size();
  for (std::size_t i = 0; i < n; ++i) {
    out.data()[i] = a.data()[i] + b.data()[i];
  }

  if (req) {
    auto an = a.node();
    auto bn = b.node();
    auto on = out.node();
    Tensor::Node *on_ptr = on.get();
    on->parents = {an, bn};
    on->backward_fn = [an, bn, on_ptr, n]() {
      if (an->requires_grad) {
        for (std::size_t i = 0; i < n; ++i)
          an->grad[i] += on_ptr->grad[i];
      }
      if (bn->requires_grad) {
        for (std::size_t i = 0; i < n; ++i)
          bn->grad[i] += on_ptr->grad[i];
      }
    };
  }
  return out;
}

Tensor add_bias(const Tensor &x, const Tensor &bias) {
  ensure_valid(x, "add_bias");
  ensure_valid(bias, "add_bias");
  if (x.ndim() != 2 || bias.ndim() != 1 || x.cols() != bias.size()) {
    throw std::invalid_argument("add_bias: expected (N, D) and (D,).");
  }

  const std::size_t rows = x.rows();
  const std::size_t cols = x.cols();
  const bool req = x.requires_grad() || bias.requires_grad();
  Tensor out(x.shape(), req);

  for (std::size_t r = 0; r < rows; ++r) {
    const std::size_t off = r * cols;
    for (std::size_t c = 0; c < cols; ++c) {
      out.data()[off + c] = x.data()[off + c] + bias.data()[c];
    }
  }

  if (req) {
    auto xn = x.node();
    auto bn = bias.node();
    auto on = out.node();
    Tensor::Node *on_ptr = on.get();
    on->parents = {xn, bn};
    on->backward_fn = [xn, bn, on_ptr, rows, cols]() {
      if (xn->requires_grad) {
        const std::size_t n = rows * cols;
        for (std::size_t i = 0; i < n; ++i)
          xn->grad[i] += on_ptr->grad[i];
      }
      if (bn->requires_grad) {
        for (std::size_t r = 0; r < rows; ++r) {
          const std::size_t off = r * cols;
          for (std::size_t c = 0; c < cols; ++c) {
            bn->grad[c] += on_ptr->grad[off + c];
          }
        }
      }
    };
  }
  return out;
}

Tensor sub(const Tensor &a, const Tensor &b) {
  ensure_valid(a, "sub");
  ensure_valid(b, "sub");
  ensure_same_shape(a, b, "sub");

  const bool req = a.requires_grad() || b.requires_grad();
  Tensor out(a.shape(), req);
  const std::size_t n = a.size();
  for (std::size_t i = 0; i < n; ++i) {
    out.data()[i] = a.data()[i] - b.data()[i];
  }

  if (req) {
    auto an = a.node();
    auto bn = b.node();
    auto on = out.node();
    Tensor::Node *on_ptr = on.get();
    on->parents = {an, bn};
    on->backward_fn = [an, bn, on_ptr, n]() {
      if (an->requires_grad) {
        for (std::size_t i = 0; i < n; ++i)
          an->grad[i] += on_ptr->grad[i];
      }
      if (bn->requires_grad) {
        for (std::size_t i = 0; i < n; ++i)
          bn->grad[i] -= on_ptr->grad[i];
      }
    };
  }
  return out;
}

Tensor mul(const Tensor &a, const Tensor &b) {
  ensure_valid(a, "mul");
  ensure_valid(b, "mul");
  ensure_same_shape(a, b, "mul");

  const bool req = a.requires_grad() || b.requires_grad();
  Tensor out(a.shape(), req);
  const std::size_t n = a.size();
  for (std::size_t i = 0; i < n; ++i) {
    out.data()[i] = a.data()[i] * b.data()[i];
  }

  if (req) {
    auto an = a.node();
    auto bn = b.node();
    auto on = out.node();
    Tensor::Node *on_ptr = on.get();
    on->parents = {an, bn};
    on->backward_fn = [an, bn, on_ptr, n]() {
      if (an->requires_grad) {
        for (std::size_t i = 0; i < n; ++i)
          an->grad[i] += on_ptr->grad[i] * bn->data[i];
      }
      if (bn->requires_grad) {
        for (std::size_t i = 0; i < n; ++i)
          bn->grad[i] += on_ptr->grad[i] * an->data[i];
      }
    };
  }
  return out;
}

Tensor matmul(const Tensor &a, const Tensor &b) {
  ensure_valid(a, "matmul");
  ensure_valid(b, "matmul");
  if (a.ndim() != 2 || b.ndim() != 2 || a.cols() != b.rows()) {
    throw std::invalid_argument(
        "matmul: expected 2D tensors with matching inner dimensions.");
  }

  const std::size_t m = a.rows();
  const std::size_t k = a.cols();
  const std::size_t n = b.cols();
  const bool req = a.requires_grad() || b.requires_grad();
  Tensor out({m, n}, req);

  // Loop order i-p-j with hoisted row pointers + restrict for
  // auto-vectorization
  const Scalar *PHALA_RESTRICT ap = a.data().data();
  const Scalar *PHALA_RESTRICT bp = b.data().data();
  Scalar *PHALA_RESTRICT op = out.data().data();

  for (std::size_t i = 0; i < m; ++i) {
    Scalar *PHALA_RESTRICT op_row = op + i * n;
    const Scalar *PHALA_RESTRICT ap_row = ap + i * k;
    for (std::size_t p = 0; p < k; ++p) {
      const Scalar aip = ap_row[p];
      const Scalar *PHALA_RESTRICT bp_row = bp + p * n;
      for (std::size_t j = 0; j < n; ++j) {
        op_row[j] += aip * bp_row[j];
      }
    }
  }

  if (req) {
    auto an = a.node();
    auto bn = b.node();
    auto on = out.node();
    Tensor::Node *on_ptr = on.get();
    on->parents = {an, bn};
    on->backward_fn = [an, bn, on_ptr, m, k, n]() {
      if (an->requires_grad) {
        // dA += dC @ B^T
        for (std::size_t i = 0; i < m; ++i) {
          for (std::size_t p = 0; p < k; ++p) {
            Scalar acc = 0.0;
            for (std::size_t j = 0; j < n; ++j) {
              acc += on_ptr->grad[i * n + j] * bn->data[p * n + j];
            }
            an->grad[i * k + p] += acc;
          }
        }
      }
      if (bn->requires_grad) {
        const Scalar *PHALA_RESTRICT ad = an->data.data();
        const Scalar *PHALA_RESTRICT gc = on_ptr->grad.data();
        Scalar *PHALA_RESTRICT gb = bn->grad.data();

        for (std::size_t i = 0; i < m; ++i) {
          const Scalar *PHALA_RESTRICT ad_row = ad + i * k;
          const Scalar *PHALA_RESTRICT gc_row = gc + i * n;
          for (std::size_t p = 0; p < k; ++p) {
            const Scalar aip = ad_row[p];
            Scalar *PHALA_RESTRICT gb_row = gb + p * n;
            for (std::size_t j = 0; j < n; ++j) {
              gb_row[j] += aip * gc_row[j];
            }
          }
        }
      }
    };
  }
  return out;
}

Tensor relu(const Tensor &x) {
  ensure_valid(x, "relu");
  const bool req = x.requires_grad();
  Tensor out(x.shape(), req);
  const std::size_t n = x.size();
  for (std::size_t i = 0; i < n; ++i) {
    out.data()[i] = x.data()[i] > 0.0 ? x.data()[i] : 0.0;
  }

  if (req) {
    auto xn = x.node();
    auto on = out.node();
    Tensor::Node *on_ptr = on.get();
    on->parents = {xn};
    on->backward_fn = [xn, on_ptr, n]() {
      for (std::size_t i = 0; i < n; ++i) {
        if (xn->data[i] > 0.0) {
          xn->grad[i] += on_ptr->grad[i];
        }
      }
    };
  }
  return out;
}

Tensor tanh_act(const Tensor &x) {
  ensure_valid(x, "tanh_act");
  const bool req = x.requires_grad();
  Tensor out(x.shape(), req);
  const std::size_t n = x.size();
  for (std::size_t i = 0; i < n; ++i) {
    out.data()[i] = std::tanh(x.data()[i]);
  }

  if (req) {
    auto xn = x.node();
    auto on = out.node();
    Tensor::Node *on_ptr = on.get();
    on->parents = {xn};
    on->backward_fn = [xn, on_ptr, n]() {
      for (std::size_t i = 0; i < n; ++i) {
        const Scalar t = on_ptr->data[i];
        xn->grad[i] += on_ptr->grad[i] * (1.0 - t * t);
      }
    };
  }
  return out;
}

Tensor leaky_relu(const Tensor &x, Scalar negative_slope) {
  ensure_valid(x, "leaky_relu");
  if (negative_slope < 0.0) {
    throw std::invalid_argument("leaky_relu: negative_slope must be >= 0.");
  }

  const bool req = x.requires_grad();
  Tensor out(x.shape(), req);
  const std::size_t n = x.size();
  for (std::size_t i = 0; i < n; ++i) {
    const Scalar v = x.data()[i];
    out.data()[i] = v > 0.0 ? v : negative_slope * v;
  }

  if (req) {
    auto xn = x.node();
    auto on = out.node();
    Tensor::Node *on_ptr = on.get();
    on->parents = {xn};
    on->backward_fn = [xn, on_ptr, n, negative_slope]() {
      for (std::size_t i = 0; i < n; ++i) {
        const Scalar slope = xn->data[i] > 0.0 ? 1.0 : negative_slope;
        xn->grad[i] += on_ptr->grad[i] * slope;
      }
    };
  }
  return out;
}

Tensor gelu(const Tensor &x) {
  ensure_valid(x, "gelu");
  constexpr Scalar kSqrt2OverPi = 0.7978845608028654; // std::sqrt(2.0 / pi)
  constexpr Scalar kCubic = 0.044715;

  const bool req = x.requires_grad();
  Tensor out(x.shape(), req);
  const std::size_t n = x.size();
  for (std::size_t i = 0; i < n; ++i) {
    const Scalar v = x.data()[i];
    const Scalar u = kSqrt2OverPi * (v + kCubic * v * v * v);
    out.data()[i] = 0.5 * v * (1.0 + std::tanh(u));
  }

  if (req) {
    auto xn = x.node();
    auto on = out.node();
    Tensor::Node *on_ptr = on.get();
    on->parents = {xn};
    on->backward_fn = [xn, on_ptr, n]() {
      for (std::size_t i = 0; i < n; ++i) {
        const Scalar v = xn->data[i];
        const Scalar u = kSqrt2OverPi * (v + kCubic * v * v * v);
        const Scalar t = std::tanh(u);
        const Scalar du_dx = kSqrt2OverPi * (1.0 + 3.0 * kCubic * v * v);
        const Scalar dy_dx = 0.5 * (1.0 + t) + 0.5 * v * (1.0 - t * t) * du_dx;
        xn->grad[i] += on_ptr->grad[i] * dy_dx;
      }
    };
  }
  return out;
}

Tensor softmax(const Tensor &x) {
  ensure_valid(x, "softmax");
  const std::size_t rows = x.rows();
  const std::size_t cols = x.cols();
  const bool req = x.requires_grad();
  Tensor out(x.shape(), req);

  for (std::size_t r = 0; r < rows; ++r) {
    const std::size_t off = r * cols;
    Scalar max_val = x.data()[off];
    for (std::size_t c = 1; c < cols; ++c) {
      max_val = std::max(max_val, x.data()[off + c]);
    }

    Scalar sum_exp = 0.0;
    for (std::size_t c = 0; c < cols; ++c) {
      const Scalar e = std::exp(x.data()[off + c] - max_val);
      out.data()[off + c] = e;
      sum_exp += e;
    }
    const Scalar inv_sum = 1.0 / sum_exp;
    for (std::size_t c = 0; c < cols; ++c) {
      out.data()[off + c] *= inv_sum;
    }
  }

  if (req) {
    auto xn = x.node();
    auto on = out.node();
    Tensor::Node *on_ptr = on.get();
    on->parents = {xn};
    on->backward_fn = [xn, on_ptr, rows, cols]() {
      for (std::size_t r = 0; r < rows; ++r) {
        const std::size_t off = r * cols;
        Scalar dot = 0.0;
        for (std::size_t c = 0; c < cols; ++c) {
          dot += on_ptr->grad[off + c] * on_ptr->data[off + c];
        }
        for (std::size_t c = 0; c < cols; ++c) {
          xn->grad[off + c] +=
              on_ptr->data[off + c] * (on_ptr->grad[off + c] - dot);
        }
      }
    };
  }
  return out;
}

Tensor sum(const Tensor &x) {
  ensure_valid(x, "sum");
  const bool req = x.requires_grad();
  const Scalar total = std::accumulate(x.data().begin(), x.data().end(), 0.0);
  Tensor out = Tensor::scalar(total, req);

  if (req) {
    auto xn = x.node();
    auto on = out.node();
    Tensor::Node *on_ptr = on.get();
    on->parents = {xn};
    on->backward_fn = [xn, on_ptr]() {
      const Scalar g = on_ptr->grad[0];
      for (Scalar &xg : xn->grad)
        xg += g;
    };
  }
  return out;
}

Tensor mean(const Tensor &x) {
  ensure_valid(x, "mean");
  const bool req = x.requires_grad();
  const Scalar inv_n = 1.0 / static_cast<Scalar>(x.size());
  const Scalar total = std::accumulate(x.data().begin(), x.data().end(), 0.0);
  Tensor out = Tensor::scalar(total * inv_n, req);

  if (req) {
    auto xn = x.node();
    auto on = out.node();
    Tensor::Node *on_ptr = on.get();
    on->parents = {xn};
    on->backward_fn = [xn, on_ptr, inv_n]() {
      const Scalar g = on_ptr->grad[0] * inv_n;
      for (Scalar &xg : xn->grad)
        xg += g;
    };
  }
  return out;
}

Tensor mse_loss(const Tensor &pred, const Tensor &target) {
  ensure_valid(pred, "mse_loss");
  ensure_valid(target, "mse_loss");
  ensure_same_shape(pred, target, "mse_loss");

  const std::size_t n = pred.size();
  const Scalar inv_n = 1.0 / static_cast<Scalar>(n);
  Scalar acc = 0.0;
  for (std::size_t i = 0; i < n; ++i) {
    const Scalar d = pred.data()[i] - target.data()[i];
    acc += d * d;
  }

  const bool req = pred.requires_grad() || target.requires_grad();
  Tensor out = Tensor::scalar(acc * inv_n, req);

  if (req) {
    auto pn = pred.node();
    auto tn = target.node();
    auto on = out.node();
    Tensor::Node *on_ptr = on.get();
    on->parents = {pn, tn};
    on->backward_fn = [pn, tn, on_ptr, n, inv_n]() {
      const Scalar scale = 2.0 * inv_n * on_ptr->grad[0];
      for (std::size_t i = 0; i < n; ++i) {
        const Scalar d = pn->data[i] - tn->data[i];
        if (pn->requires_grad)
          pn->grad[i] += scale * d;
        if (tn->requires_grad)
          tn->grad[i] -= scale * d;
      }
    };
  }
  return out;
}

Tensor huber_loss(const Tensor &pred, const Tensor &target, Scalar delta) {
  ensure_valid(pred, "huber_loss");
  ensure_valid(target, "huber_loss");
  ensure_same_shape(pred, target, "huber_loss");
  if (delta <= 0.0) {
    throw std::invalid_argument("huber_loss: delta must be > 0.");
  }

  const std::size_t n = pred.size();
  const Scalar inv_n = 1.0 / static_cast<Scalar>(n);
  Scalar acc = 0.0;
  for (std::size_t i = 0; i < n; ++i) {
    const Scalar d = pred.data()[i] - target.data()[i];
    const Scalar ad = std::abs(d);
    acc += (ad <= delta) ? (0.5 * d * d) : (delta * (ad - 0.5 * delta));
  }

  const bool req = pred.requires_grad() || target.requires_grad();
  Tensor out = Tensor::scalar(acc * inv_n, req);

  if (req) {
    auto pn = pred.node();
    auto tn = target.node();
    auto on = out.node();
    Tensor::Node *on_ptr = on.get();
    on->parents = {pn, tn};
    on->backward_fn = [pn, tn, on_ptr, n, inv_n, delta]() {
      const Scalar scale = inv_n * on_ptr->grad[0];
      for (std::size_t i = 0; i < n; ++i) {
        const Scalar d = pn->data[i] - tn->data[i];
        const Scalar ad = std::abs(d);
        const Scalar g = (ad <= delta) ? d : (d > 0.0 ? delta : -delta);
        if (pn->requires_grad)
          pn->grad[i] += scale * g;
        if (tn->requires_grad)
          tn->grad[i] -= scale * g;
      }
    };
  }
  return out;
}

Tensor detach(const Tensor &x) {
  ensure_valid(x, "detach");
  return Tensor(x.shape(), x.data(), false);
}

Tensor exp_op(const Tensor &x) {
  ensure_valid(x, "exp_op");
  const bool req = x.requires_grad();
  Tensor out(x.shape(), req);
  const std::size_t n = x.size();
  for (std::size_t i = 0; i < n; ++i) {
    out.data()[i] = std::exp(x.data()[i]);
  }

  if (req) {
    auto xn = x.node();
    auto on = out.node();
    Tensor::Node *on_ptr = on.get();
    on->parents = {xn};
    on->backward_fn = [xn, on_ptr, n]() {
      for (std::size_t i = 0; i < n; ++i) {
        xn->grad[i] += on_ptr->grad[i] * on_ptr->data[i];
      }
    };
  }
  return out;
}

Tensor log_op(const Tensor &x) {
  ensure_valid(x, "log_op");
  const bool req = x.requires_grad();
  Tensor out(x.shape(), req);
  const std::size_t n = x.size();
  for (std::size_t i = 0; i < n; ++i) {
    const Scalar v = x.data()[i];
    if (v <= 0.0) {
      throw std::domain_error(
          "log_op: input elements must be strictly positive.");
    }
    out.data()[i] = std::log(v);
  }

  if (req) {
    auto xn = x.node();
    auto on = out.node();
    Tensor::Node *on_ptr = on.get();
    on->parents = {xn};
    on->backward_fn = [xn, on_ptr, n]() {
      for (std::size_t i = 0; i < n; ++i) {
        xn->grad[i] += on_ptr->grad[i] / xn->data[i];
      }
    };
  }
  return out;
}

Tensor clamp(const Tensor &x, Scalar min_val, Scalar max_val) {
  ensure_valid(x, "clamp");
  if (min_val > max_val) {
    throw std::invalid_argument("clamp: min_val must be <= max_val.");
  }

  const bool req = x.requires_grad();
  Tensor out(x.shape(), req);
  const std::size_t n = x.size();
  for (std::size_t i = 0; i < n; ++i) {
    out.data()[i] = std::clamp(x.data()[i], min_val, max_val);
  }

  if (req) {
    auto xn = x.node();
    auto on = out.node();
    Tensor::Node *on_ptr = on.get();
    on->parents = {xn};
    on->backward_fn = [xn, on_ptr, n, min_val, max_val]() {
      for (std::size_t i = 0; i < n; ++i) {
        const Scalar v = xn->data[i];
        if (v >= min_val && v <= max_val) {
          xn->grad[i] += on_ptr->grad[i];
        }
      }
    };
  }
  return out;
}

Tensor log_softmax(const Tensor &x) {
  ensure_valid(x, "log_softmax");
  const std::size_t rows = x.rows();
  const std::size_t cols = x.cols();
  const bool req = x.requires_grad();
  Tensor out(x.shape(), req);

  for (std::size_t r = 0; r < rows; ++r) {
    const std::size_t off = r * cols;
    Scalar max_val = x.data()[off];
    for (std::size_t c = 1; c < cols; ++c) {
      max_val = std::max(max_val, x.data()[off + c]);
    }

    Scalar sum_exp = 0.0;
    for (std::size_t c = 0; c < cols; ++c) {
      sum_exp += std::exp(x.data()[off + c] - max_val);
    }
    const Scalar log_z = max_val + std::log(sum_exp);
    for (std::size_t c = 0; c < cols; ++c) {
      out.data()[off + c] = x.data()[off + c] - log_z;
    }
  }

  if (req) {
    auto xn = x.node();
    auto on = out.node();
    Tensor::Node *on_ptr = on.get();
    on->parents = {xn};
    on->backward_fn = [xn, on_ptr, rows, cols]() {
      for (std::size_t r = 0; r < rows; ++r) {
        const std::size_t off = r * cols;
        Scalar grad_sum = 0.0;
        for (std::size_t c = 0; c < cols; ++c) {
          grad_sum += on_ptr->grad[off + c];
        }
        for (std::size_t c = 0; c < cols; ++c) {
          const Scalar prob = std::exp(on_ptr->data[off + c]);
          xn->grad[off + c] += on_ptr->grad[off + c] - prob * grad_sum;
        }
      }
    };
  }
  return out;
}

Tensor gather(const Tensor &x, const std::vector<std::size_t> &indices) {
  ensure_valid(x, "gather");
  if (x.ndim() != 2) {
    throw std::invalid_argument(
        "gather: expected a 2D tensor of shape (N, A).");
  }
  const std::size_t rows = x.rows();
  const std::size_t cols = x.cols();
  if (indices.size() != rows) {
    throw std::invalid_argument(
        "gather: indices.size() must match tensor rows.");
  }

  const bool req = x.requires_grad();
  Tensor out({rows}, req);
  for (std::size_t r = 0; r < rows; ++r) {
    if (indices[r] >= cols) {
      throw std::out_of_range("gather: action index out of bounds.");
    }
    out.data()[r] = x.data()[r * cols + indices[r]];
  }

  if (req) {
    auto xn = x.node();
    auto on = out.node();
    Tensor::Node *on_ptr = on.get();
    on->parents = {xn};
    on->backward_fn = [xn, on_ptr, rows, cols, indices]() {
      for (std::size_t r = 0; r < rows; ++r) {
        xn->grad[r * cols + indices[r]] += on_ptr->grad[r];
      }
    };
  }
  return out;
}

Tensor dueling_combine(const Tensor &value, const Tensor &advantage) {
  ensure_valid(value, "dueling_combine");
  ensure_valid(advantage, "dueling_combine");
  if (value.ndim() != 2 || value.cols() != 1 || advantage.ndim() != 2) {
    throw std::invalid_argument(
        "dueling_combine: expected value (N, 1) and advantage (N, A).");
  }
  const std::size_t rows = advantage.rows();
  const std::size_t cols = advantage.cols();
  if (value.rows() != rows) {
    throw std::invalid_argument("dueling_combine: batch dimension mismatch.");
  }

  const Scalar inv_cols = 1.0 / static_cast<Scalar>(cols);
  const bool req = value.requires_grad() || advantage.requires_grad();
  Tensor out({rows, cols}, req);

  for (std::size_t r = 0; r < rows; ++r) {
    const std::size_t off = r * cols;
    Scalar mean_adv = 0.0;
    for (std::size_t c = 0; c < cols; ++c) {
      mean_adv += advantage.data()[off + c];
    }
    mean_adv *= inv_cols;

    const Scalar v = value.data()[r];
    for (std::size_t c = 0; c < cols; ++c) {
      out.data()[off + c] = v + (advantage.data()[off + c] - mean_adv);
    }
  }

  if (req) {
    auto vn = value.node();
    auto an = advantage.node();
    auto on = out.node();
    Tensor::Node *on_ptr = on.get();
    on->parents = {vn, an};
    on->backward_fn = [vn, an, on_ptr, rows, cols, inv_cols]() {
      for (std::size_t r = 0; r < rows; ++r) {
        const std::size_t off = r * cols;
        Scalar grad_sum = 0.0;
        for (std::size_t c = 0; c < cols; ++c) {
          grad_sum += on_ptr->grad[off + c];
        }
        if (vn->requires_grad) {
          vn->grad[r] += grad_sum;
        }
        if (an->requires_grad) {
          const Scalar grad_mean = grad_sum * inv_cols;
          for (std::size_t c = 0; c < cols; ++c) {
            an->grad[off + c] += on_ptr->grad[off + c] - grad_mean;
          }
        }
      }
    };
  }
  return out;
}

Tensor weighted_mse_loss(const Tensor &pred, const Tensor &target,
                         const Tensor &weights) {
  ensure_valid(pred, "weighted_mse_loss");
  ensure_valid(target, "weighted_mse_loss");
  ensure_valid(weights, "weighted_mse_loss");
  ensure_same_shape(pred, target, "weighted_mse_loss");
  ensure_same_shape(pred, weights, "weighted_mse_loss");

  const std::size_t n = pred.size();
  const Scalar inv_n = 1.0 / static_cast<Scalar>(n);
  Scalar acc = 0.0;
  for (std::size_t i = 0; i < n; ++i) {
    const Scalar d = pred.data()[i] - target.data()[i];
    acc += weights.data()[i] * d * d;
  }

  const bool req = pred.requires_grad() || target.requires_grad();
  Tensor out = Tensor::scalar(acc * inv_n, req);

  if (req) {
    auto pn = pred.node();
    auto tn = target.node();
    auto wn = weights.node();
    auto on = out.node();
    Tensor::Node *on_ptr = on.get();
    on->parents = {pn, tn};
    on->backward_fn = [pn, tn, wn, on_ptr, n, inv_n]() {
      const Scalar scale = 2.0 * inv_n * on_ptr->grad[0];
      for (std::size_t i = 0; i < n; ++i) {
        const Scalar d = pn->data[i] - tn->data[i];
        const Scalar g = scale * wn->data[i] * d;
        if (pn->requires_grad)
          pn->grad[i] += g;
        if (tn->requires_grad)
          tn->grad[i] -= g;
      }
    };
  }
  return out;
}

Tensor weighted_huber_loss(const Tensor &pred, const Tensor &target,
                           const Tensor &weights, Scalar delta) {
  ensure_valid(pred, "weighted_huber_loss");
  ensure_valid(target, "weighted_huber_loss");
  ensure_valid(weights, "weighted_huber_loss");
  ensure_same_shape(pred, target, "weighted_huber_loss");
  ensure_same_shape(pred, weights, "weighted_huber_loss");
  if (delta <= 0.0) {
    throw std::invalid_argument("weighted_huber_loss: delta must be > 0.");
  }

  const std::size_t n = pred.size();
  const Scalar inv_n = 1.0 / static_cast<Scalar>(n);
  Scalar acc = 0.0;
  for (std::size_t i = 0; i < n; ++i) {
    const Scalar d = pred.data()[i] - target.data()[i];
    const Scalar ad = std::abs(d);
    const Scalar h =
        (ad <= delta) ? (0.5 * d * d) : (delta * (ad - 0.5 * delta));
    acc += weights.data()[i] * h;
  }

  const bool req = pred.requires_grad() || target.requires_grad();
  Tensor out = Tensor::scalar(acc * inv_n, req);

  if (req) {
    auto pn = pred.node();
    auto tn = target.node();
    auto wn = weights.node();
    auto on = out.node();
    Tensor::Node *on_ptr = on.get();
    on->parents = {pn, tn};
    on->backward_fn = [pn, tn, wn, on_ptr, n, inv_n, delta]() {
      const Scalar scale = inv_n * on_ptr->grad[0];
      for (std::size_t i = 0; i < n; ++i) {
        const Scalar d = pn->data[i] - tn->data[i];
        const Scalar ad = std::abs(d);
        const Scalar g = (ad <= delta) ? d : (d > 0.0 ? delta : -delta);
        const Scalar wg = scale * wn->data[i] * g;
        if (pn->requires_grad)
          pn->grad[i] += wg;
        if (tn->requires_grad)
          tn->grad[i] -= wg;
      }
    };
  }
  return out;
}

} // namespace phala::nn
