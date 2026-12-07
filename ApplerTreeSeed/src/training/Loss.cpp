#include "training/Loss.hpp"

#include <algorithm>
#include <cmath>
#include <stdexcept>

namespace at {

Variable cross_entropy(const Variable& logits, const std::vector<int>& targets) {
    const Tensor& x = logits.value();
    if (x.ndim() < 1 || x.ndim() > 3)
        throw std::invalid_argument("cross_entropy : logits [V], [N,V] ou [B,T,V] attendus");
    const int64_t vocab = x.dim(-1);
    if (vocab <= 0) throw std::invalid_argument("cross_entropy : vocabulaire vide");
    if (x.numel() % vocab != 0)
        throw std::invalid_argument("cross_entropy : shape des logits invalide");
    const int64_t count = x.numel() / vocab;
    if (count <= 0 || static_cast<int64_t>(targets.size()) != count)
        throw std::invalid_argument("cross_entropy : nombre de cibles incorrect");

    Tensor probabilities(x.shape());
    double total_loss = 0.0;
    for (int64_t row = 0; row < count; ++row) {
        const int target = targets[static_cast<size_t>(row)];
        if (target < 0 || static_cast<int64_t>(target) >= vocab)
            throw std::out_of_range("cross_entropy : cible hors vocabulaire");
        const float* input = x.data() + row * vocab;
        float* probs = probabilities.data() + row * vocab;
        float maximum = input[0];
        for (int64_t j = 1; j < vocab; ++j) maximum = std::max(maximum, input[j]);
        double exp_sum = 0.0;
        for (int64_t j = 0; j < vocab; ++j) {
            probs[j] = std::exp(input[j] - maximum);
            exp_sum += probs[j];
        }
        const double log_denom = std::log(exp_sum);
        total_loss += static_cast<double>(maximum) + log_denom - input[target];
        for (int64_t j = 0; j < vocab; ++j)
            probs[j] = static_cast<float>(probs[j] / exp_sum);
        probs[target] -= 1.0f;
    }

    const float inv_count = 1.0f / static_cast<float>(count);
    const float loss_value = static_cast<float>(total_loss / count);
    Variable loss(Tensor({1}, {loss_value}), logits.requires_grad());
    if (logits.requires_grad()) {
        const std::shared_ptr<Node> parent = logits.node();
        loss.node()->parents.push_back(parent);
        loss.node()->backward_fn = [parent, probabilities, inv_count](const Tensor& grad_out) {
            Tensor grad = probabilities.clone();
            const float multiplier = grad_out.data()[0] * inv_count;
            for (int64_t i = 0; i < grad.numel(); ++i) grad.data()[i] *= multiplier;
            parent->accumulate_grad(grad);
        };
    }
    return loss;
}

} // namespace at
