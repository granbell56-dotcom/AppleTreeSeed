#include "model/FeedForward.hpp"

#include <stdexcept>

namespace at {

FeedForward::FeedForward(int64_t model_dim, Random& rng,
                         int64_t hidden_dim, bool bias)
    : model_dim_(model_dim),
      hidden_dim_(hidden_dim == 0 ? 4 * model_dim : hidden_dim),
      first_(model_dim_, hidden_dim_, rng, bias),
      second_(hidden_dim_, model_dim_, rng, bias) {
    if (model_dim <= 0 || hidden_dim < 0 || hidden_dim_ <= 0)
        throw std::invalid_argument("FeedForward: dimensions doivent etre positives");
}

Variable FeedForward::forward(const Variable& x) const {
    return second_.forward(gelu(first_.forward(x)));
}

std::vector<Variable> FeedForward::parameters() const {
    auto p = first_.parameters();
    const auto q = second_.parameters();
    p.insert(p.end(), q.begin(), q.end());
    return p;
}

} // namespace at
