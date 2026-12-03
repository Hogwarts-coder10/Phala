// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 V SS Karthik

#pragma once

#include <span>
#include <stdexcept>
#include <vector>

#include "phala/core/types.hpp"
#include "phala/core/validation.hpp"
#include "phala/random/rng.hpp"

namespace phala::env {

class DiscreteSpace {
public:
  explicit DiscreteSpace(i64 n) : n_(n) {
    if (n <= 0) {
      throw std::invalid_argument("DiscreteSpace size n must be positive");
    }
  }

  [[nodiscard]] i64 n() const noexcept { return n_; }

  [[nodiscard]] bool contains(i64 x) const noexcept { return x >= 0 && x < n_; }

  [[nodiscard]] i64 sample(random::Rng &rng) const {
    return rng.uniform_int(0, n_ - 1);
  }

  constexpr bool operator==(const DiscreteSpace &) const noexcept = default;

private:
  i64 n_;
};

class BoxSpace {
public:
  BoxSpace(std::vector<Scalar> low, std::vector<Scalar> high,
           std::vector<usize> shape = {})
      : low_(std::move(low)), high_(std::move(high)), shape_(std::move(shape)) {
    if (low_.empty() || low_.size() != high_.size()) {
      throw std::invalid_argument(
          "BoxSpace low and high must be non-empty and of equal size");
    }
    for (usize i = 0; i < low_.size(); ++i) {
      core::check_finite(low_[i], "low");
      core::check_finite(high_[i], "high");
      if (low_[i] > high_[i]) {
        throw std::invalid_argument("BoxSpace requires low[i] <= high[i]");
      }
    }
    if (shape_.empty()) {
      shape_ = {low_.size()};
    } else {
      usize total = 1;
      for (usize d : shape_) {
        if (d == 0) {
          throw std::invalid_argument(
              "BoxSpace shape dimensions must be positive");
        }
        total *= d;
      }
      if (total != low_.size()) {
        throw std::invalid_argument(
            "BoxSpace shape product must match low/high size");
      }
    }
  }

  [[nodiscard]] const std::vector<Scalar> &low() const noexcept { return low_; }
  [[nodiscard]] const std::vector<Scalar> &high() const noexcept {
    return high_;
  }
  [[nodiscard]] const std::vector<usize> &shape() const noexcept {
    return shape_;
  }
  [[nodiscard]] usize size() const noexcept { return low_.size(); }

  [[nodiscard]] bool contains(std::span<const Scalar> x) const noexcept {
    if (x.size() != low_.size()) {
      return false;
    }
    for (usize i = 0; i < x.size(); ++i) {
      if (!std::isfinite(x[i]) || x[i] < low_[i] || x[i] > high_[i]) {
        return false;
      }
    }
    return true;
  }

  [[nodiscard]] std::vector<Scalar> sample(random::Rng &rng) const {
    std::vector<Scalar> out(low_.size());
    for (usize i = 0; i < low_.size(); ++i) {
      out[i] =
          (low_[i] == high_[i]) ? low_[i] : rng.uniform_real(low_[i], high_[i]);
    }
    return out;
  }

private:
  std::vector<Scalar> low_;
  std::vector<Scalar> high_;
  std::vector<usize> shape_;
};

} // namespace phala::env
