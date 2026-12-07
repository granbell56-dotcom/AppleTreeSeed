#pragma once

#include <cstdint>
#include <vector>
#include "autograd/Variable.hpp"

namespace at {

// Optimiseur Adam avec decoupled weight decay (AdamW).
class AdamW {
public:
    explicit AdamW(const std::vector<Variable>& parameters,
                   float lr = 1e-3f, float beta1 = 0.9f,
                   float beta2 = 0.999f, float eps = 1e-8f,
                   float weight_decay = 0.01f);

    void step();
    void zero_grad();
    void set_lr(float lr);
    float lr() const { return lr_; }
    uint64_t steps() const { return step_; }

private:
    std::vector<Variable> parameters_;
    std::vector<Tensor> first_moment_;
    std::vector<Tensor> second_moment_;
    float lr_, beta1_, beta2_, eps_, weight_decay_;
    uint64_t step_ = 0;
};

// Retourne la norme globale avant écrêtage; un seuil positif est requis.
float clip_grad_norm(const std::vector<Variable>& parameters, float max_norm);

} // namespace at
