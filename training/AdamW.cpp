#include "training/AdamW.hpp"

#include <cmath>
#include <cstddef>
#include <stdexcept>

namespace at {
namespace {
void validate_lr(float lr) {
    if (!std::isfinite(lr) || lr < 0.0f)
        throw std::invalid_argument("AdamW : le taux d'apprentissage doit etre positif ou nul");
}
}

AdamW::AdamW(const std::vector<Variable>& parameters, float lr,
             float beta1, float beta2, float eps, float weight_decay)
    : parameters_(parameters), lr_(lr), beta1_(beta1), beta2_(beta2),
      eps_(eps), weight_decay_(weight_decay) {
    validate_lr(lr);
    if (!(beta1 >= 0.0f && beta1 < 1.0f) || !(beta2 >= 0.0f && beta2 < 1.0f) ||
        !std::isfinite(beta1) || !std::isfinite(beta2))
        throw std::invalid_argument("AdamW : beta doit appartenir a [0,1)");
    if (!(eps > 0.0f) || !std::isfinite(eps) ||
        !(weight_decay >= 0.0f) || !std::isfinite(weight_decay))
        throw std::invalid_argument("AdamW : eps doit etre positif et weight_decay positif ou nul");
    first_moment_.reserve(parameters_.size());
    second_moment_.reserve(parameters_.size());
    for (const Variable& p : parameters_) {
        if (!p.defined()) throw std::invalid_argument("AdamW : parametre non defini");
        first_moment_.push_back(Tensor::zeros(p.value().shape()));
        second_moment_.push_back(Tensor::zeros(p.value().shape()));
    }
}

void AdamW::step() {
    ++step_;
    const double correction1 = 1.0 - std::pow(static_cast<double>(beta1_), static_cast<double>(step_));
    const double correction2 = 1.0 - std::pow(static_cast<double>(beta2_), static_cast<double>(step_));
    for (size_t p = 0; p < parameters_.size(); ++p) {
        Variable& parameter = parameters_[p];
        if (!parameter.has_grad()) continue;
        Tensor& weights = parameter.value();
        const Tensor& grad = parameter.grad();
        Tensor& m = first_moment_[p];
        Tensor& v = second_moment_[p];
        for (int64_t i = 0; i < weights.numel(); ++i) {
            const float g = grad.data()[i];
            m.data()[i] = beta1_ * m.data()[i] + (1.0f - beta1_) * g;
            v.data()[i] = beta2_ * v.data()[i] + (1.0f - beta2_) * g * g;
            const double m_hat = m.data()[i] / correction1;
            const double v_hat = v.data()[i] / correction2;
            const double update = m_hat / (std::sqrt(v_hat) + eps_);
            // La decroissance est appliquee aux poids, independamment du gradient.
            weights.data()[i] = static_cast<float>(weights.data()[i] * (1.0f - lr_ * weight_decay_)
                                                   - lr_ * update);
        }
    }
}

void AdamW::zero_grad() {
    for (Variable& parameter : parameters_) parameter.zero_grad();
}

void AdamW::set_lr(float lr) {
    validate_lr(lr);
    lr_ = lr;
}

float clip_grad_norm(const std::vector<Variable>& parameters, float max_norm) {
    if (!(max_norm > 0.0f) || !std::isfinite(max_norm))
        throw std::invalid_argument("clip_grad_norm : max_norm doit etre positif et fini");
    double squared_norm = 0.0;
    for (const Variable& p : parameters) {
        if (!p.has_grad()) continue;
        const Tensor& g = p.grad();
        for (int64_t i = 0; i < g.numel(); ++i)
            squared_norm += static_cast<double>(g.data()[i]) * g.data()[i];
    }
    const float norm = static_cast<float>(std::sqrt(squared_norm));
    if (norm > max_norm) {
        const float factor = max_norm / (norm + 1e-12f);
        for (const Variable& p : parameters) {
            if (!p.has_grad()) continue;
            Tensor& g = p.node()->grad;
            for (int64_t i = 0; i < g.numel(); ++i) g.data()[i] *= factor;
        }
    }
    return norm;
}

} // namespace at
