#include <cmath>
#include <cstddef>
#include <iostream>
#include <vector>

#include "autograd/Variable.hpp"
#include "autograd/gradcheck.hpp"
#include "core/Random.hpp"
#include "model/Block.hpp"

using namespace at;
using Vars = std::vector<Variable>;
static int ok = 0, fail = 0;
#define CHECK(c) do { if (c) ++ok; else { ++fail; std::cout << "FAIL line " << __LINE__ << ": " #c "\n"; } } while (0)

static Variable linear(const Variable& x, const Variable& w, const Variable& b) {
    return add(matmul(x, w), b);
}
static Variable norm(const Variable& x, const Variable& g, const Variable& b) {
    Variable xc = sub(x, mean(x, -1, true));
    Variable inv = rsqrt(add_scalar(mean(mul(xc, xc), -1, true), 1e-5f));
    return add(mul(mul(xc, inv), g), b);
}
static Variable attention(const Variable& x, const Vars& p, size_t& i) {
    const Variable qw = p[i++]; const Variable qb = p[i++];
    const Variable kw = p[i++]; const Variable kb = p[i++];
    const Variable vw = p[i++]; const Variable vb = p[i++];
    const int64_t t = x.value().dim(1);
    Variable q = linear(x, qw, qb).reshape({1, 1, t, 2});
    Variable k = linear(x, kw, kb).reshape({1, 1, t, 2});
    Variable v = linear(x, vw, vb).reshape({1, 1, t, 2});
    Variable scores = scale(matmul(q, transpose(k, -1, -2)), 1.0f / std::sqrt(2.0f));
    Variable out = transpose(matmul(softmax(causal_mask(scores)), v), 1, 2)
                       .reshape({1, t, 2});
    const Variable ow = p[i++]; const Variable ob = p[i++];
    return linear(out, ow, ob);
}
static Variable block_function(const Vars& v) {
    size_t i = 1; // v[0] est l entree
    const Variable g1 = v[i++]; const Variable b1 = v[i++];
    Variable normalized = norm(v[0], g1, b1);
    Variable attended = attention(normalized, v, i);
    Variable h = add(v[0], attended);
    const Variable g2 = v[i++]; const Variable b2 = v[i++];
    Variable z = norm(h, g2, b2);
    const Variable w1 = v[i++]; const Variable bff1 = v[i++];
    const Variable w2 = v[i++]; const Variable bff2 = v[i++];
    Variable ff = linear(gelu(linear(z, w1, bff1)), w2, bff2);
    return add(h, ff);
}

int main() {
    Random rng(83);
    Block block(2, 1, rng, true, 3);
    Variable x(rng.normal_tensor({1, 3, 2}, 0.0f, 0.25f), true);
    Variable y = block.forward(x);
    CHECK(y.value().shape() == std::vector<int64_t>({1, 3, 2}));
    CHECK(block.parameters().size() == 16);
    CHECK(block.num_params() == 2 * 2 + 4 * (2 * 2 + 2) + 2 * 2 + (2 * 3 + 3 + 3 * 2 + 2));

    Tensor base = x.value().clone();
    Tensor changed = base.clone();
    changed.data()[4] += 3.0f;
    changed.data()[5] -= 2.0f;
    Tensor a = block.forward(Variable(base, false)).value();
    Tensor b = block.forward(Variable(changed, false)).value();
    for (int64_t pos = 0; pos < 2; ++pos)
        for (int64_t d = 0; d < 2; ++d)
            CHECK(std::fabs(a.data()[pos * 2 + d] - b.data()[pos * 2 + d]) < 1e-5f);

    auto params = block.parameters();
    std::vector<Tensor> inputs;
    inputs.push_back(base);
    for (const Variable& p : params) inputs.push_back(p.value());
    Tensor weights = rng.normal_tensor({1, 3, 2}, 0.0f, 0.5f);
    CHECK(gradcheck([weights](const Vars& v) {
        return sum(mul(block_function(v), Variable(weights, false)));
    }, inputs, 1e-3f, 6e-2f, false));

    sum(block.forward(x)).backward();
    CHECK(x.has_grad());
    for (const Variable& p : block.parameters()) CHECK(p.has_grad());
    std::cout << ok << " OK, " << fail << " echec(s)\n";
    return fail ? 1 : 0;
}
