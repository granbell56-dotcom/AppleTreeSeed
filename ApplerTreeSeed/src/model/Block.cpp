#include "model/Block.hpp"

namespace at {

Block::Block(int64_t model_dim, int64_t num_heads, Random& rng,
             bool bias, int64_t feedforward_dim)
    : model_dim_(model_dim), ln1_(model_dim),
      attention_(model_dim, num_heads, rng, bias), ln2_(model_dim),
      feedforward_(model_dim, rng, feedforward_dim, bias) {}

Variable Block::forward(const Variable& x) const {
    Variable h = add(x, attention_.forward(ln1_.forward(x), true));
    return add(h, feedforward_.forward(ln2_.forward(h)));
}

std::vector<Variable> Block::parameters() const {
    auto p = ln1_.parameters();
    auto append = [&p](const std::vector<Variable>& q) {
        p.insert(p.end(), q.begin(), q.end());
    };
    append(attention_.parameters());
    append(ln2_.parameters());
    append(feedforward_.parameters());
    return p;
}

} // namespace at
