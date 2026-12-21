// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 V SS Karthik

#pragma once

#include <cstddef>
#include <cstdint>
#include <vector>

#include "phala/nn/tensor.hpp"

namespace phala::nn {

    enum class Activation {
        None,
        ReLU,
        LeakyReLU,
        GeLU,
        Tanh,
        SoftMax,
    };

    class Linear {
    public:
        Linear(
            std::size_t in_features,
            std::size_t out_features,
            bool use_relu_init = true,
            std::uint64_t seed = 42
        );

        [[nodiscard]] Tensor forward(const Tensor& x) const;
        [[nodiscard]] std::vector<Tensor> parameters() const;
        void zero_grad();

        [[nodiscard]] std::size_t in_features() const noexcept { return in_features_; }
        [[nodiscard]] std::size_t out_features() const noexcept { return out_features_; }
        [[nodiscard]] Tensor& weight() noexcept { return weight_; }
        [[nodiscard]] const Tensor& weight() const noexcept { return weight_; }
        [[nodiscard]] Tensor& bias() noexcept { return bias_; }
        [[nodiscard]] const Tensor& bias() const noexcept { return bias_; }

    private:
        std::size_t in_features_{0};
        std::size_t out_features_{0};
        Tensor weight_;
        Tensor bias_;
    };

    class MLP {
    public:
        MLP(
            const std::vector<std::size_t>& layer_sizes,
            Activation hidden_activation = Activation::ReLU,
            Activation output_activation = Activation::None,
            std::uint64_t seed = 42
        );

        [[nodiscard]] Tensor forward(const Tensor& x) const;
        [[nodiscard]] std::vector<Tensor> parameters() const;
        void zero_grad();

        // Target-network synchronization (M24 DQN / Actor-Critic)
        void hard_update_from(const MLP& source);
        void soft_update_from(const MLP& source, Scalar tau);

        [[nodiscard]] const std::vector<Linear>& layers() const noexcept { return layers_; }
        [[nodiscard]] std::size_t input_dim() const noexcept { return input_dim_; }
        [[nodiscard]] std::size_t output_dim() const noexcept { return output_dim_; }

    private:
        std::size_t input_dim_{0};
        std::size_t output_dim_{0};
        Activation hidden_activation_{Activation::ReLU};
        Activation output_activation_{Activation::None};
        std::vector<Linear> layers_;
    };

} // namespace phala::nn
