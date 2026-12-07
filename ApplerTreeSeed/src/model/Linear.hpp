// Linear.hpp
#pragma once
#include "core/Random.hpp"
#include "model/Module.hpp"

namespace at {

// y = x·W + b,  x : [..., in]  ->  [..., out]
class Linear : public Module {
public:
    Linear(int64_t in, int64_t out, Random& rng, bool bias = true);
    Variable forward(const Variable& x) const;
    std::vector<Variable> parameters() const override;

    Variable W;      // [in, out]
    Variable b;      // [out]
    bool has_bias;
};

} // namespace at