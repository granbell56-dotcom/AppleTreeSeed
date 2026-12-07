#pragma once
#include "model/Module.hpp"
#include "model/Linear.hpp"

namespace at {

// Self-attention multi-têtes sur x de forme [batch, sequence, dimension].
class Attention : public Module {
public:
    Attention(int64_t model_dim, int64_t num_heads, Random& rng, bool bias = true);
    Variable forward(const Variable& x, bool causal = false) const;
    std::vector<Variable> parameters() const override;

    int64_t model_dim() const { return model_dim_; }
    int64_t num_heads() const { return num_heads_; }
    int64_t head_dim() const { return head_dim_; }
private:
    int64_t model_dim_, num_heads_, head_dim_;
    Linear query_, key_, value_, output_;
};

} // namespace at
