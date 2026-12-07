#pragma once
#include "model/Attention.hpp"
#include "model/FeedForward.hpp"
#include "model/LayerNorm.hpp"

namespace at {

// Bloc Transformer pre-LN : x + Attention(LN(x)), puis x + MLP(LN(x)).
class Block : public Module {
public:
    // Si feedforward_dim vaut 0, sa valeur est 4 * model_dim.
    Block(int64_t model_dim, int64_t num_heads, Random& rng,
          bool bias = true, int64_t feedforward_dim = 0);
    Variable forward(const Variable& x) const;
    std::vector<Variable> parameters() const override;

private:
    int64_t model_dim_;
    LayerNorm ln1_;
    Attention attention_;
    LayerNorm ln2_;
    FeedForward feedforward_;
};

} // namespace at
