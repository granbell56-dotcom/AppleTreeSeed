#include "core/activations.hpp"
#include <algorithm>
#include <cmath>
#include <stdexcept>

namespace at {

Tensor relu(const Tensor& x) {
    Tensor out = x.clone();
    float* p = out.data();
    for (int64_t i = 0; i < out.numel(); ++i)
        p[i] = p[i] > 0.0f ? p[i] : 0.0f;
    return out;
}

Tensor gelu(const Tensor& x) {
    const float k = 0.7978845608028654f; // sqrt(2/pi)
    Tensor out = x.clone();
    float* p = out.data();
    for (int64_t i = 0; i < out.numel(); ++i) {
        float v = p[i];
        p[i] = 0.5f * v * (1.0f + std::tanh(k * (v + 0.044715f * v * v * v)));
    }
    return out;
}

Tensor softmax(const Tensor& x) {
    if (x.ndim() == 0 || x.empty())
        throw std::invalid_argument("softmax: tenseur vide");
    const int64_t n    = x.dim(-1);          // taille de la dernière dim
    const int64_t rows = x.numel() / n;      // nombre de "lignes"
    Tensor out = x.clone();
    float* p = out.data();
    for (int64_t r = 0; r < rows; ++r) {
        float* row = p + r * n;
        float mx = *std::max_element(row, row + n);
        float s = 0.0f;
        for (int64_t j = 0; j < n; ++j) { row[j] = std::exp(row[j] - mx); s += row[j]; }
        for (int64_t j = 0; j < n; ++j) row[j] /= s;
    }
    return out;
}

} // namespace at