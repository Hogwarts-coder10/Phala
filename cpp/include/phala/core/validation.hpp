// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 V SS Karthik

#pragma once

#include <cmath>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>

#include "phala/core/types.hpp"

namespace phala::core {
inline void check_finite(Scalar value, std::string_view name = "value") {
  if (!std::isfinite(value)) {
    throw std::invalid_argument(std::string(name) +
                                " must be finite(got NaN or Inf");
  }
}

inline void check_non_negative(Scalar value, std::string_view name = "value") {
  check_finite(value, name);
  if (value < 0.0) {
    throw std::invalid_argument(std::string(name) + " must be non-negative");
  }
}

inline void check_in_range(Scalar value, Scalar low, Scalar high,
                           std::string_view name = "value") {
  check_finite(value);
  if (value < low || value > high) {
    throw std::invalid_argument(std::string(name) + " is out of range [" +
                                std::to_string(low) + ", " +
                                std::to_string(high) + "]");
  }
}

inline void check_probability(Scalar p, std::string_view name = "probability") {
  check_in_range(p, 0.0, 1.0, name);
}

inline void check_discount_factor(Scalar gamma) {
  check_in_range(gamma, 0.0, 1.0, "discount_factor");
}

inline void
check_probability_distribution(std::span<const Scalar> probs, Scalar tol = 1e-9,
                               std::string_view name = "probability") {
  if (probs.empty()) {
    throw std::invalid_argument(std::string(name) + " must not be empty");
  }

  Scalar sum = 0.0;
  for (Scalar p : probs) {
    check_probability(p, name);
    sum += p;
  }
  if (std::abs(sum - 1.0) > tol) {
    throw std::invalid_argument(std::string(name) + " must sum to 1.0 (got " +
                                std::to_string(sum) + ")");
  }
}

inline void check_index_bounds(i64 index, i64 size,
                               std::string_view name = "index") {
  if (size <= 0 || index < 0 || index >= size) {
    throw std::out_of_range(std::string(name) + " (" + std::to_string(index) +
                            ") out of bounds for size " + std::to_string(size));
  }
}

} // namespace phala::core
