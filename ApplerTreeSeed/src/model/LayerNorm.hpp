// LayerNorm.hpp
#pragma once
#include "model/Module.hpp"

namespace at {

// Normalise la dernière dimension : y = gamma * (x - mu) / sqrt(var + eps) + beta
class LayerNorm : public Module {
public:
    explicit LayerNorm(int64_t dim, float eps = 1e-5f);
    Variable forward(const Variable& x) const;
    std::vector<Variable> parameters() const override;

    Variable gamma;   // [dim], initialisé à 1
    Variable beta;    // [dim], initialisé à 0
    float eps;
};

} // namespace at