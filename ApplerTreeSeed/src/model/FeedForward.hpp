#pragma once
#include "model/Linear.hpp"

namespace at {

// Reseau positionnel : Linear -> GELU -> Linear.
class FeedForward : public Module {
public:
    // Si hidden_dim vaut 0, la dimension cachee vaut 4 * model_dim.
    explicit FeedForward(int64_t model_dim, Random& rng,
                         int64_t hidden_dim = 0, bool bias = true);
    Variable forward(const Variable& x) const;
    std::vector<Variable> parameters() const override;

    int64_t model_dim() const { return model_dim_; }
    int64_t hidden_dim() const { return hidden_dim_; }

private:
    int64_t model_dim_, hidden_dim_;
    Linear first_, second_;
};

} // namespace at
