#include "autograd/Node.hpp"

namespace at {

void Node::accumulate_grad(const Tensor& g) {
    if (!has_grad) {
        grad = g.clone();
        has_grad = true;
    } else {
        grad = grad + g;     // mêmes shapes (garanti par sum_to_shape)
    }
}

} // namespace at