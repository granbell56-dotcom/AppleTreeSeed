// LayerNorm.cpp
#include "model/LayerNorm.hpp"

namespace at {

LayerNorm::LayerNorm(int64_t dim, float eps_)
    : gamma(Tensor::ones({dim}), true),
      beta(Tensor::zeros({dim}), true),
      eps(eps_) {}

Variable LayerNorm::forward(const Variable& x) const {
    Variable mu  = mean(x, -1, true);                  // [..., 1]
    Variable xc  = sub(x, mu);                         // centré
    Variable var = mean(mul(xc, xc), -1, true);        // [..., 1]
    Variable inv = rsqrt(add_scalar(var, eps));        // [..., 1]
    Variable xn  = mul(xc, inv);                       // normalisé
    return add(mul(xn, gamma), beta);
}

std::vector<Variable> LayerNorm::parameters() const { return {gamma, beta}; }

} // namespace at