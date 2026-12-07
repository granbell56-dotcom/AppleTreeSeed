#pragma once
#include <cstdint>
#include <random>
#include <vector>
#include "core/Tensor.hpp"

namespace at {

// Générateur reproductible : même graine => mêmes poids.
class Random {
public:
    explicit Random(uint64_t seed = 42) : gen_(seed) {}
    void seed(uint64_t s) { gen_.seed(s); }

    float uniform(float a, float b);
    float normal(float mean, float stddev);

    Tensor uniform_tensor(const std::vector<int64_t>& shape, float a, float b);
    Tensor normal_tensor(const std::vector<int64_t>& shape, float mean, float stddev);

    // Poids d'une couche linéaire, shape [fan_in, fan_out]
    // Xavier : U(-l, l), l = sqrt(6 / (fan_in + fan_out))   (tanh, softmax, attention)
    Tensor xavier_uniform(int64_t fan_in, int64_t fan_out);
    // He : N(0, sqrt(2 / fan_in))                            (ReLU / GELU)
    Tensor he_normal(int64_t fan_in, int64_t fan_out);

private:
    std::mt19937_64 gen_;
};

} // namespace at