// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 V SS Karthik

#pragma once

#include <cstddef>
#include <vector>

#include "phala/nn/tensor.hpp"

namespace phala::nn {

    Scalar clip_grad_norm(const std::vector<Tensor>& params, Scalar max_norm);

    class SGD {
    public:
        SGD(std::vector<Tensor> params, Scalar lr = 1e-2, Scalar max_grad_norm = 0.0);

        void step();
        void zero_grad();

        [[nodiscard]] Scalar lr() const noexcept { return lr_; }
        void set_lr(Scalar lr);

    private:
        std::vector<Tensor> params_;
        Scalar lr_;
        Scalar max_grad_norm_;
    };

    class Adam {
    public:
        Adam(
            std::vector<Tensor> params,
             Scalar lr = 1e-3,
             Scalar beta1 = 0.9,
             Scalar beta2 = 0.999,
             Scalar eps = 1e-8,
             Scalar max_grad_norm = 0.0
        );

        void step();
        void zero_grad();

        [[nodiscard]] Scalar lr() const noexcept { return lr_; }
        void set_lr(Scalar lr);
        [[nodiscard]] std::size_t step_count() const noexcept { return t_; }

    private:
        std::vector<Tensor> params_;
        std::vector<std::vector<Scalar>> m_;
        std::vector<std::vector<Scalar>> v_;
        Scalar lr_;
        Scalar beta1_;
        Scalar beta2_;
        Scalar eps_;
        Scalar max_grad_norm_;
        std::size_t t_{0};
    };

} // namespace phala::nn
