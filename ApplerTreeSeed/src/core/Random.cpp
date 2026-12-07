#include "core/Random.hpp"
#include <cmath>

namespace at {

float Random::uniform(float a, float b) {
    std::uniform_real_distribution<float> d(a, b);
    return d(gen_);
}

float Random::normal(float mean, float stddev) {
    std::normal_distribution<float> d(mean, stddev);
    return d(gen_);
}

Tensor Random::uniform_tensor(const std::vector<int64_t>& shape, float a, float b) {
    Tensor t(shape);
    std::uniform_real_distribution<float> d(a, b);
    float* p = t.data();
    for (int64_t i = 0; i < t.numel(); ++i) p[i] = d(gen_);
    return t;
}

Tensor Random::normal_tensor(const std::vector<int64_t>& shape, float mean, float stddev) {
    Tensor t(shape);
    std::normal_distribution<float> d(mean, stddev);
    float* p = t.data();
    for (int64_t i = 0; i < t.numel(); ++i) p[i] = d(gen_);
    return t;
}

Tensor Random::xavier_uniform(int64_t fan_in, int64_t fan_out) {
    float l = std::sqrt(6.0f / static_cast<float>(fan_in + fan_out));
    return uniform_tensor({fan_in, fan_out}, -l, l);
}

Tensor Random::he_normal(int64_t fan_in, int64_t fan_out) {
    float s = std::sqrt(2.0f / static_cast<float>(fan_in));
    return normal_tensor({fan_in, fan_out}, 0.0f, s);
}

} // namespace at