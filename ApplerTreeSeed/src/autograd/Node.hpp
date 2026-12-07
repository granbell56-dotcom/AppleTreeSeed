#pragma once
#include <functional>
#include <memory>
#include <vector>

#include "core/Tensor.hpp"

namespace at {

struct Node {
    Tensor value;
    Tensor grad;                 // vide tant que pas alloué
    bool requires_grad = false;
    bool has_grad = false;

    std::vector<std::shared_ptr<Node>> parents;
    // Reçoit le gradient de la sortie, ajoute la contribution aux parents.
    std::function<void(const Tensor& grad_out)> backward_fn;

    // grad += g  (alloue à zéro au premier appel)
    void accumulate_grad(const Tensor& g);
};

} // namespace at