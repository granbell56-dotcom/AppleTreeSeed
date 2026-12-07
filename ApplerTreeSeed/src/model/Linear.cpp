// Linear.cpp
#include "model/Linear.hpp"

namespace at {

Linear::Linear(int64_t in, int64_t out, Random& rng, bool bias)
    : W(rng.xavier_uniform(in, out), true),
      b(Tensor::zeros({out}), true),
      has_bias(bias) {}

Variable Linear::forward(const Variable& x) const {
    Variable y = matmul(x, W);
    return has_bias ? add(y, b) : y;
}

std::vector<Variable> Linear::parameters() const {
    if (has_bias) return {W, b};
    return {W};
}

} // namespace at