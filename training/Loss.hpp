#pragma once

#include <vector>
#include "autograd/Variable.hpp"

namespace at {

// Entropie croisee moyenne pour des logits [N,V], [B,T,V] ou [V] (un exemple).
// Les cibles sont les indices de classe, aplatis dans l'ordre des logits.
Variable cross_entropy(const Variable& logits, const std::vector<int>& targets);

} // namespace at
