#pragma once
#include <algorithm>
#include <cmath>
#include <functional>
#include <iostream>
#include <vector>

#include "autograd/Variable.hpp"
#include "core/Tensor.hpp"

namespace at {

// Vérifie le gradient analytique de f (qui doit renvoyer un scalaire [1])
// par rapport à chaque entrée, avec des différences finies centrées.
// Retourne true si l'écart relatif max est sous `tol`.
inline bool gradcheck(const std::function<Variable(const std::vector<Variable>&)>& f,
                      const std::vector<Tensor>& inputs,
                      float eps = 1e-2f, float tol = 2e-2f, bool verbose = true) {
    // 1) gradient analytique
    std::vector<Variable> vars;
    for (const Tensor& t : inputs) vars.emplace_back(t.clone(), true);
    Variable loss = f(vars);
    loss.backward();

    double worst = 0.0;
    for (size_t k = 0; k < inputs.size(); ++k) {
        const Tensor& ana = vars[k].grad();
        for (int64_t i = 0; i < inputs[k].numel(); ++i) {
            // 2) gradient numérique : (f(x+eps) - f(x-eps)) / 2eps
            auto eval = [&](float delta) {
                std::vector<Variable> vs;
                for (size_t m = 0; m < inputs.size(); ++m) {
                    Tensor t = inputs[m].clone();
                    if (m == k) t.data()[i] += delta;
                    vs.emplace_back(t, false);
                }
                return f(vs).value().data()[0];
            };
            float num = (eval(+eps) - eval(-eps)) / (2.0f * eps);
            float a = ana.data()[i];
            double err = std::fabs(a - num) / std::max(1.0, (double)std::fabs(a) + std::fabs(num));
            worst = std::max(worst, err);
            if (verbose && err > tol)
                std::cout << "  gradcheck: entree " << k << " indice " << i
                          << " analytique=" << a << " numerique=" << num << "\n";
        }
    }
    if (verbose) std::cout << "  gradcheck: ecart relatif max = " << worst << "\n";
    return worst <= tol;
}

} // namespace at