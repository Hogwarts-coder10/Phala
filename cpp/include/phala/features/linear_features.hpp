// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 V SS Karthik

#pragma once

#include <span>
#include <string>
#include <vector>

#include "phala/core/types.hpp"

namespace phala::features {

struct FeatureActivation {
  usize index{0};
  Scalar value{0.0};
};

class FeatureExtractor {
public:
  virtual ~FeatureExtractor() = default;

  [[nodiscard]] virtual i64 state_dim() const noexcept = 0;
  [[nodiscard]] virtual i64 num_features() const noexcept = 0;
  [[nodiscard]] virtual bool is_sparse() const noexcept = 0;
  [[nodiscard]] virtual std::string name() const = 0;

  // Dense feature vector phi(s) of length num_features()
  virtual void extract_dense(std::span<const Scalar> state,
                             std::span<Scalar> out) const = 0;

  // Sparse active (index, value) pairs; defaults to all non-zero entries
  virtual void extract_sparse(std::span<const Scalar> state,
                              std::vector<FeatureActivation> &out) const;

  [[nodiscard]] std::vector<Scalar>
  transform(std::span<const Scalar> state) const;
};

// Sutton & Barto Asymmetric Multi-Tiling Grid Discretizer
class TileCoding final : public FeatureExtractor {
public:
  TileCoding(std::vector<Scalar> low, std::vector<Scalar> high,
             std::vector<i64> tiles_per_dim, i64 num_tilings = 8);

  [[nodiscard]] i64 state_dim() const noexcept override {
    return static_cast<i64>(low_.size());
  }
  [[nodiscard]] i64 num_features() const noexcept override {
    return total_features_;
  }
  [[nodiscard]] bool is_sparse() const noexcept override { return true; }
  [[nodiscard]] std::string name() const override { return "TileCoding"; }

  [[nodiscard]] i64 num_tilings() const noexcept { return num_tilings_; }
  [[nodiscard]] const std::vector<i64> &tiles_per_dim() const noexcept {
    return tiles_per_dim_;
  }

  void extract_dense(std::span<const Scalar> state,
                     std::span<Scalar> out) const override;
  void extract_sparse(std::span<const Scalar> state,
                      std::vector<FeatureActivation> &out) const override;

  // Fast active tile indices (each with value 1.0)
  void active_tiles(std::span<const Scalar> state,
                    std::vector<usize> &out_indices) const;

private:
  std::vector<Scalar> low_;
  std::vector<Scalar> high_;
  std::vector<i64> tiles_per_dim_;
  i64 num_tilings_;
  i64 features_per_tiling_{0};
  i64 total_features_{0};
  std::vector<Scalar> tile_widths_;
  std::vector<usize> strides_;
};

// Radial Basis Function (RBF) Network Feature Extractor
class RBFFeatures final : public FeatureExtractor {
public:
  RBFFeatures(std::vector<Scalar> low, std::vector<Scalar> high,
              std::vector<i64> centers_per_dim, Scalar sigma = 0.25,
              bool include_bias = true);

  [[nodiscard]] i64 state_dim() const noexcept override {
    return static_cast<i64>(low_.size());
  }
  [[nodiscard]] i64 num_features() const noexcept override {
    return total_features_;
  }
  [[nodiscard]] bool is_sparse() const noexcept override { return false; }
  [[nodiscard]] std::string name() const override { return "RBFFeatures"; }

  [[nodiscard]] Scalar sigma() const noexcept { return sigma_; }
  [[nodiscard]] bool include_bias() const noexcept { return include_bias_; }
  [[nodiscard]] i64 num_centers() const noexcept { return num_centers_; }

  void extract_dense(std::span<const Scalar> state,
                     std::span<Scalar> out) const override;

private:
  std::vector<Scalar> low_;
  std::vector<Scalar> high_;
  std::vector<i64> centers_per_dim_;
  Scalar sigma_;
  Scalar inv_two_sigma_sq_;
  bool include_bias_;
  i64 num_centers_{0};
  i64 total_features_{0};
  std::vector<Scalar> centers_; // row-major (num_centers, state_dim)
};

} // namespace phala::features
