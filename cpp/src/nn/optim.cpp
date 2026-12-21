// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 V SS Karthik

#include "phala/nn/optim.hpp"

#include <cmath>
#include <stdexcept>

namespace phala::nn {

    Scalar clip_grad_norm(const std::vector<Tensor>& params, Scalar max_norm) {
        if (max_norm <= 0.0) {
            return 0.0;
        }

        Scalar norm_sq = 0.0;
        for (const auto& p : params) {
            if (!p.requires_grad()) continue;
            for (Scalar g : p.grad()) {
                norm_sq += g * g;
            }
        }

        const Scalar total_norm = std::sqrt(norm_sq);
        if (total_norm > max_norm) {
            const Scalar scale = max_norm / (total_norm + 1e-12);
            for (auto p : params) {
                if (!p.requires_grad()) continue;
                for (Scalar& g : p.grad()) {
                    g *= scale;
                }
            }
        }
        return total_norm;
    }

    SGD::SGD(std::vector<Tensor> params, Scalar lr, Scalar max_grad_norm)
    : params_(std::move(params)), lr_(lr), max_grad_norm_(max_grad_norm) {
        if (lr <= 0.0) {
            throw std::invalid_argument("SGD: learning rate must be > 0.");
        }
        if (max_grad_norm < 0.0) {
            throw std::invalid_argument("SGD: max_grad_norm must be >= 0.");
        }
    }

    void SGD::set_lr(Scalar lr) {
        if (lr <= 0.0) {
            throw std::invalid_argument("SGD: learning rate must be > 0.");
        }
        lr_ = lr;
    }

    void SGD::step() {
        if (max_grad_norm_ > 0.0) {
            clip_grad_norm(params_, max_grad_norm_);
        }
        for (auto& p : params_) {
            if (!p.requires_grad()) continue;
            for (std::size_t i = 0; i < p.size(); ++i) {
                p.data()[i] -= lr_ * p.grad()[i];
            }
        }
    }

    void SGD::zero_grad() {
        for (auto& p : params_) {
            p.zero_grad();
        }
    }

    Adam::Adam(
        std::vector<Tensor> params,
        Scalar lr,
        Scalar beta1,
        Scalar beta2,
        Scalar eps,
        Scalar max_grad_norm
    )
    : params_(std::move(params)),
    lr_(lr),
    beta1_(beta1),
    beta2_(beta2),
    eps_(eps),
    max_grad_norm_(max_grad_norm) {
        if (lr <= 0.0) {
            throw std::invalid_argument("Adam: learning rate must be > 0.");
        }
        if (beta1 <= 0.0 || beta1 >= 1.0 || beta2 <= 0.0 || beta2 >= 1.0) {
            throw std::invalid_argument("Adam: beta1 and beta2 must be in (0, 1).");
        }
        if (eps <= 0.0) {
            throw std::invalid_argument("Adam: eps must be > 0.");
        }
        if (max_grad_norm < 0.0) {
            throw std::invalid_argument("Adam: max_grad_norm must be >= 0.");
        }

        m_.reserve(params_.size());
        v_.reserve(params_.size());
        for (const auto& p : params_) {
            m_.emplace_back(p.size(), 0.0);
            v_.emplace_back(p.size(), 0.0);
        }
    }

    void Adam::set_lr(Scalar lr) {
        if (lr <= 0.0) {
            throw std::invalid_argument("Adam: learning rate must be > 0.");
        }
        lr_ = lr;
    }

    void Adam::step() {
        if (max_grad_norm_ > 0.0) {
            clip_grad_norm(params_, max_grad_norm_);
        }

        ++t_;
        const Scalar bc1 = 1.0 - std::pow(beta1_, static_cast<Scalar>(t_));
        const Scalar bc2 = 1.0 - std::pow(beta2_, static_cast<Scalar>(t_));

        for (std::size_t idx = 0; idx < params_.size(); ++idx) {
            auto& p = params_[idx];
            if (!p.requires_grad()) continue;

            auto& m = m_[idx];
            auto& v = v_[idx];
            for (std::size_t i = 0; i < p.size(); ++i) {
                const Scalar g = p.grad()[i];
                m[i] = beta1_ * m[i] + (1.0 - beta1_) * g;
                v[i] = beta2_ * v[i] + (1.0 - beta2_) * g * g;
                const Scalar m_hat = m[i] / bc1;
                const Scalar v_hat = v[i] / bc2;
                p.data()[i] -= lr_ * m_hat / (std::sqrt(v_hat) + eps_);
            }
        }
    }

    void Adam::zero_grad() {
        for (auto& p : params_) {
            p.zero_grad();
        }
    }

} // namespace phala::nn
