#pragma once
#include <vector>
#include "autograd/Variable.hpp"

namespace at {

// Toute brique avec des poids expose ses paramètres :
// l'optimiseur (AdamW) et les checkpoints en auront besoin.
class Module {
public:
    virtual ~Module() = default;
    virtual std::vector<Variable> parameters() const = 0;
    void zero_grad() {
        for (Variable& p : parameters()) p.zero_grad();
    }
    int64_t num_params() const {
        int64_t n = 0;
        for (const Variable& p : parameters()) n += p.value().numel();
        return n;
    }
};

} // namespace at