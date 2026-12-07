#include "training/Scheduler.hpp"

#include <cmath>
#include <stdexcept>

namespace at {

Scheduler::Scheduler(float max_lr, float min_lr, int64_t warmup_steps, int64_t total_steps)
    : max_lr_(max_lr), min_lr_(min_lr), warmup_(warmup_steps), total_(total_steps) {
    if (max_lr <= 0.0f || min_lr < 0.0f || min_lr > max_lr)
        throw std::invalid_argument("Scheduler: learning rates invalides");
    if (warmup_steps < 0 || total_steps <= 0 || warmup_steps > total_steps)
        throw std::invalid_argument("Scheduler: nombre d'etapes invalide");
}

float Scheduler::lr_at(int64_t step) const {
    if (warmup_ > 0 && step < warmup_)
        return max_lr_ * static_cast<float>(step + 1) / static_cast<float>(warmup_);
    if (step >= total_) return min_lr_;
    const double span = static_cast<double>(total_ - warmup_);
    const double t = span > 0.0 ? static_cast<double>(step - warmup_) / span : 1.0;
    const double c = 0.5 * (1.0 + std::cos(3.14159265358979323846 * t));
    return min_lr_ + static_cast<float>(c) * (max_lr_ - min_lr_);
}

}  // namespace at