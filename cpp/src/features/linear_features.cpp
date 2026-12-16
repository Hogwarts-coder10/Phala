// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 V SS Karthik

#include "phala/features/linear_features.hpp"

#include <algorithm>
#include <cmath>
#include <stdexcept>

namespace phala::features {

void FeatureExtractor::extract_sparse(
    std::span<const Scalar> state, std::vector<FeatureActivation> &out) const {
  std::vector<Scalar> dense(static_cast<usize>(num_features()), 0.0);
  extract_dense(state, dense);
  out.clear();
  for (usize i = 0; i < dense.size(); ++i) {
    if (dense[i] != 0.0) {
      out.push_back(FeatureActivation{.index = i, .value = dense[i]});
    }
  }
}

std::vector<Scalar>
FeatureExtractor::transform(std::span<const Scalar> state) const {
  std::vector<Scalar> out(static_cast<usize>(num_features()), 0.0);
  extract_dense(state, out);
  return out;
}

// -----------------------------------------------------------------------------
// TileCoding
// -----------------------------------------------------------------------------
TileCoding::TileCoding(std::vector<Scalar> low, std::vector<Scalar> high,
                       std::vector<i64> tiles_per_dim, i64 num_tilings)
    : low_(std::move(low)), high_(std::move(high)),
      tiles_per_dim_(std::move(tiles_per_dim)), num_tilings_(num_tilings) {
  if (low_.empty() || low_.size() != high_.size() ||
      low_.size() != tiles_per_dim_.size()) {
    throw std::invalid_argument("TileCoding low, high, and tiles_per_dim must "
                                "be non-empty and of equal dimension");
  }
  if (num_tilings_ <= 0) {
    throw std::invalid_argument("TileCoding num_tilings must be > 0");
  }

  const usize dims = low_.size();
  tile_widths_.resize(dims);
  strides_.resize(dims);

  i64 prod = 1;
  for (usize d = 0; d < dims; ++d) {
    if (!(high_[d] > low_[d])) {
      throw std::invalid_argument(
          "TileCoding requires high[d] > low[d] for all dimensions");
    }
    if (tiles_per_dim_[d] <= 0) {
      throw std::invalid_argument("TileCoding tiles_per_dim[d] must be > 0");
    }
    tile_widths_[d] =
        (high_[d] - low_[d]) / static_cast<Scalar>(tiles_per_dim_[d]);
    prod *= tiles_per_dim_[d];
  }

  strides_[dims - 1] = 1;
  for (usize i = dims - 1; i > 0; --i) {
    strides_[i - 1] = strides_[i] * static_cast<usize>(tiles_per_dim_[i]);
  }

  features_per_tiling_ = prod;
  total_features_ = features_per_tiling_ * num_tilings_;
}

void TileCoding::active_tiles(std::span<const Scalar> state,
                              std::vector<usize> &out_indices) const {
  if (static_cast<i64>(state.size()) != state_dim()) {
    throw std::invalid_argument("State dimension mismatch in TileCoding");
  }

  const usize dims = low_.size();
  out_indices.resize(static_cast<usize>(num_tilings_));

  for (i64 t = 0; t < num_tilings_; ++t) {
    usize local_idx = 0;
    for (usize d = 0; d < dims; ++d) {
      // Sutton asymmetric displacement: (2*d + 1) * t / num_tilings *
      // tile_width
      const Scalar shift =
          (static_cast<Scalar>((2 * static_cast<i64>(d) + 1) * t) /
           static_cast<Scalar>(num_tilings_)) *
          tile_widths_[d];
      const Scalar clamped = std::clamp(state[d], low_[d], high_[d]);
      const Scalar coord = (clamped - low_[d] + shift) / tile_widths_[d];
      i64 bin = static_cast<i64>(std::floor(coord));
      bin = std::clamp<i64>(bin, 0, tiles_per_dim_[d] - 1);
      local_idx += static_cast<usize>(bin) * strides_[d];
    }
    out_indices[static_cast<usize>(t)] =
        static_cast<usize>(t) * static_cast<usize>(features_per_tiling_) +
        local_idx;
  }
}

void TileCoding::extract_sparse(std::span<const Scalar> state,
                                std::vector<FeatureActivation> &out) const {
  std::vector<usize> indices;
  active_tiles(state, indices);
  out.resize(indices.size());
  for (usize i = 0; i < indices.size(); ++i) {
    out[i] = FeatureActivation{.index = indices[i], .value = 1.0};
  }
}

void TileCoding::extract_dense(std::span<const Scalar> state,
                               std::span<Scalar> out) const {
  if (static_cast<i64>(out.size()) != total_features_) {
    throw std::invalid_argument(
        "Output buffer size mismatch in TileCoding::extract_dense");
  }
  std::fill(out.begin(), out.end(), 0.0);
  std::vector<usize> indices;
  active_tiles(state, indices);
  for (usize idx : indices) {
    out[idx] = 1.0;
  }
}

// -----------------------------------------------------------------------------
// RBFFeatures
// -----------------------------------------------------------------------------
RBFFeatures::RBFFeatures(std::vector<Scalar> low, std::vector<Scalar> high,
                         std::vector<i64> centers_per_dim, Scalar sigma,
                         bool include_bias)
    : low_(std::move(low)), high_(std::move(high)),
      centers_per_dim_(std::move(centers_per_dim)), sigma_(sigma),
      inv_two_sigma_sq_(1.0 / (2.0 * sigma * sigma)),
      include_bias_(include_bias) {
  if (low_.empty() || low_.size() != high_.size() ||
      low_.size() != centers_per_dim_.size()) {
    throw std::invalid_argument("RBFFeatures low, high, and centers_per_dim "
                                "must be non-empty and equal dimension");
  }
  if (!(sigma_ > 0.0)) {
    throw std::invalid_argument("RBFFeatures sigma must be > 0");
  }

  const usize dims = low_.size();
  i64 prod = 1;
  for (usize d = 0; d < dims; ++d) {
    if (!(high_[d] > low_[d])) {
      throw std::invalid_argument("RBFFeatures requires high[d] > low[d]");
    }
    if (centers_per_dim_[d] <= 0) {
      throw std::invalid_argument("RBFFeatures centers_per_dim[d] must be > 0");
    }
    prod *= centers_per_dim_[d];
  }

  num_centers_ = prod;
  total_features_ = num_centers_ + (include_bias_ ? 1 : 0);
  centers_.resize(static_cast<usize>(num_centers_) * dims);

  // Build Cartesian grid of normalized centers in [0, 1]^D
  for (i64 idx = 0; idx < num_centers_; ++idx) {
    i64 rem = idx;
    for (usize d = dims; d > 0; --d) {
      const usize dim = d - 1;
      const i64 n_c = centers_per_dim_[dim];
      const i64 grid_pos = rem % n_c;
      rem /= n_c;
      const Scalar norm_c = (n_c == 1) ? 0.5
                                       : static_cast<Scalar>(grid_pos) /
                                             static_cast<Scalar>(n_c - 1);
      centers_[static_cast<usize>(idx) * dims + dim] = norm_c;
    }
  }
}

void RBFFeatures::extract_dense(std::span<const Scalar> state,
                                std::span<Scalar> out) const {
  if (static_cast<i64>(state.size()) != state_dim()) {
    throw std::invalid_argument("State dimension mismatch in RBFFeatures");
  }
  if (static_cast<i64>(out.size()) != total_features_) {
    throw std::invalid_argument("Output buffer size mismatch in RBFFeatures");
  }

  const usize dims = low_.size();
  std::vector<Scalar> norm_state(dims);
  for (usize d = 0; d < dims; ++d) {
    const Scalar clamped = std::clamp(state[d], low_[d], high_[d]);
    norm_state[d] = (clamped - low_[d]) / (high_[d] - low_[d]);
  }

  for (i64 c = 0; c < num_centers_; ++c) {
    Scalar sq_dist = 0.0;
    const usize base = static_cast<usize>(c) * dims;
    for (usize d = 0; d < dims; ++d) {
      const Scalar diff = norm_state[d] - centers_[base + d];
      sq_dist += diff * diff;
    }
    out[static_cast<usize>(c)] = std::exp(-sq_dist * inv_two_sigma_sq_);
  }

  if (include_bias_) {
    out[static_cast<usize>(num_centers_)] = 1.0;
  }
}

} // namespace phala::features
