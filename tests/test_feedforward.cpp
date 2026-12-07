#include <cmath>
#include <cstddef>
#include <iostream>
#include <vector>

#include "autograd/Variable.hpp"
#include "autograd/gradcheck.hpp"
#include "core/Random.hpp"
#include "model/FeedForward.hpp"

using namespace at;
using Vars = std::vector<Variable>;
static int ok = 0, fail = 0;
#define CHECK(c) do { if (c) ++ok; else { ++fail; std::cout << "FAIL line " << __LINE__ << ": " #c "\n"; } } while (0)

static Variable linear(const Variable& x, const Variable& w, const Variable& b) {
    return add(matmul(x, w), b);
}
static Variable ff_function(const Vars& v, const Variable& x) {
    return linear(gelu(linear(x, v[1], v[2])), v[3], v[4]);
}

int main() {
    Random rng(71);
    FeedForward ff(3, rng);
    Variable x(rng.normal_tensor({2, 4, 3}, 0.0f, 0.3f), true);
    Variable y = ff.forward(x);
    CHECK(y.value().shape() == std::vector<int64_t>({2, 4, 3}));
    CHECK(ff.hidden_dim() == 12);
    CHECK(ff.parameters().size() == 4);
    CHECK(ff.num_params() == 3 * 12 + 12 + 12 * 3 + 3);

    const auto params = ff.parameters();
    Tensor w = rng.normal_tensor({2, 4, 3}, 0.0f, 0.6f);
    std::vector<Tensor> inputs = {x.value(), params[0].value(), params[1].value(),
                                  params[2].value(), params[3].value()};
    CHECK(gradcheck([w](const Vars& v) {
        return sum(mul(ff_function(v, v[0]), Variable(w, false)));
    }, inputs, 2e-3f, 3e-2f, false));
    sum(ff.forward(x)).backward();
    CHECK(x.has_grad());
    for (const Variable& p : ff.parameters()) CHECK(p.has_grad());
    std::cout << ok << " OK, " << fail << " echec(s)\n";
    return fail ? 1 : 0;
}
