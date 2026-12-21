// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 V SS Karthik

#include "phala/nn/layers.hpp"
#include "phala/nn/tensor.hpp"

#include <cmath>
#include <random>
#include <stdexcept>

namespace phala::nn {

    namespace {

        Tensor apply_activation(const Tensor& x, Activation act) {
            switch (act) {
                case Activation::None:
                    return x;
                case Activation::ReLU:
                    return relu(x);
                case Activation::Tanh:
                    return tanh_act(x);
                case Activation::LeakyReLU:
                    return leaky_relu(x);
                case Activation::GeLU:
                    return gelu(x);
                case Activation::SoftMax:
                    return softmax(x);
            }
            throw std::invalid_argument("Unsupported activation function.");
        }

    } // namespace

    Linear::Linear(
        std::size_t in_features,
        std::size_t out_features,
        bool use_relu_init,
        std::uint64_t seed
    )
    : in_features_(in_features),
    out_features_(out_features),
    weight_({in_features, out_features}, true),
    bias_({out_features}, true) {
        if (in_features == 0 || out_features == 0) {
            throw std::invalid_argument("Linear: in_features and out_features must be > 0.");
        }

        std::mt19937_64 rng(seed);
        // He uniform for ReLU, Xavier/Glorot uniform for Tanh/Linear
        const Scalar bound = use_relu_init
        ? std::sqrt(6.0 / static_cast<Scalar>(in_features))
        : std::sqrt(6.0 / static_cast<Scalar>(in_features + out_features));

        std::uniform_real_distribution<Scalar> dist(-bound, bound);
        for (Scalar& w : weight_.data()) {
            w = dist(rng);
        }
    }

    Tensor Linear::forward(const Tensor& x) const {
        return add_bias(matmul(x, weight_), bias_);
    }

    std::vector<Tensor> Linear::parameters() const {
        return {weight_, bias_};
    }

    void Linear::zero_grad() {
        weight_.zero_grad();
        bias_.zero_grad();
    }

    MLP::MLP(
        const std::vector<std::size_t>& layer_sizes,
        Activation hidden_activation,
        Activation output_activation,
        std::uint64_t seed
    )
    : hidden_activation_(hidden_activation),
    output_activation_(output_activation) {
        if (layer_sizes.size() < 2) {
            throw std::invalid_argument("MLP: layer_sizes must contain at least input and output dims.");
        }
        input_dim_ = layer_sizes.front();
        output_dim_ = layer_sizes.back();

        layers_.reserve(layer_sizes.size() - 1);
        for (std::size_t i = 0; i + 1 < layer_sizes.size(); ++i) {
            const bool is_last = (i + 2 == layer_sizes.size());
            const bool use_relu = !is_last && (
                hidden_activation_ == Activation::ReLU ||
                hidden_activation_ == Activation::LeakyReLU ||
                hidden_activation_ == Activation::GeLU
            );

            layers_.emplace_back(
                layer_sizes[i],
                layer_sizes[i + 1],
                use_relu,
                seed + static_cast<std::uint64_t>(i) * 1009ULL
            );
        }
    }

    Tensor MLP::forward(const Tensor& x) const {
        Tensor h = x;
        for (std::size_t i = 0; i < layers_.size(); ++i) {
            h = layers_[i].forward(h);
            const bool is_last = (i + 1 == layers_.size());
            h = apply_activation(h, is_last ? output_activation_ : hidden_activation_);
        }
        return h;
    }

    std::vector<Tensor> MLP::parameters() const {
        std::vector<Tensor> params;
        params.reserve(layers_.size() * 2);
        for (const auto& layer : layers_) {
            params.push_back(layer.weight());
            params.push_back(layer.bias());
        }
        return params;
    }

    void MLP::zero_grad() {
        for (auto& layer : layers_) {
            layer.zero_grad();
        }
    }

    void MLP::hard_update_from(const MLP& source) {
        soft_update_from(source, 1.0);
    }

    void MLP::soft_update_from(const MLP& source, Scalar tau) {
        if (tau < 0.0 || tau > 1.0) {
            throw std::invalid_argument("MLP::soft_update_from: tau must be in [0, 1].");
        }
        const auto dst_params = parameters();
        const auto src_params = source.parameters();
        if (dst_params.size() != src_params.size()) {
            throw std::invalid_argument("MLP::soft_update_from: parameter count mismatch.");
        }

        const Scalar keep = 1.0 - tau;
        for (std::size_t p = 0; p < dst_params.size(); ++p) {
            auto dst = dst_params[p];
            const auto src = src_params[p];
            if (dst.shape() != src.shape()) {
                throw std::invalid_argument("MLP::soft_update_from: parameter shape mismatch");
            }
            for (std::size_t i = 0; i < dst.size(); ++i) {
                dst.data()[i] = keep * dst.data()[i] + tau * src.data()[i];
            }
        }
    }

} // namespace phala::nn
