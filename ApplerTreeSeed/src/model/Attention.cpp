#include "model/Attention.hpp"
#include <stdexcept>
#include <cmath>

namespace at {
Attention::Attention(int64_t model_dim, int64_t num_heads, Random& rng, bool bias)
    : model_dim_(model_dim), num_heads_(num_heads),
      head_dim_(num_heads > 0 ? model_dim / num_heads : 0),
      query_(model_dim, model_dim, rng, bias), key_(model_dim, model_dim, rng, bias),
      value_(model_dim, model_dim, rng, bias), output_(model_dim, model_dim, rng, bias) {
    if (model_dim <= 0 || num_heads <= 0 || model_dim % num_heads != 0)
        throw std::invalid_argument("Attention: model_dim doit etre positif et divisible par num_heads");
}
Variable Attention::forward(const Variable& x, bool causal) const {
    const auto& s = x.value().shape();
    if (s.size() != 3 || s[2] != model_dim_)
        throw std::invalid_argument("Attention::forward: entree attendue [batch, sequence, model_dim]");
    const int64_t batch=s[0], seq=s[1];
    auto split = [&](const Variable& z) { return transpose(z.reshape({batch,seq,num_heads_,head_dim_}),1,2); };
    Variable q=split(query_.forward(x)), k=split(key_.forward(x)), v=split(value_.forward(x));
    Variable scores=scale(matmul(q,transpose(k,-1,-2)),1.0f/std::sqrt(static_cast<float>(head_dim_)));
    if (causal) scores=causal_mask(scores);
    Variable probs=softmax(scores);
    Variable joined=transpose(matmul(probs,v),1,2).reshape({batch,seq,model_dim_});
    return output_.forward(joined);
}
std::vector<Variable> Attention::parameters() const {
    auto p=query_.parameters(); auto append=[&](const std::vector<Variable>& v){p.insert(p.end(),v.begin(),v.end());};
    append(key_.parameters()); append(value_.parameters()); append(output_.parameters()); return p;
}
} // namespace at
