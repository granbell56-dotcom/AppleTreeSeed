#pragma once
#include "core/Tensor.hpp"

namespace at {

// max(0, x), élément par élément
Tensor relu(const Tensor& x);

// GELU, approximation tanh (celle de GPT-2) :
// 0.5 * x * (1 + tanh( sqrt(2/pi) * (x + 0.044715 x^3) ))
Tensor gelu(const Tensor& x);

// Softmax sur la DERNIÈRE dimension, numériquement stable
// (on soustrait le max de chaque ligne avant exp).
Tensor softmax(const Tensor& x);

} // namespace at