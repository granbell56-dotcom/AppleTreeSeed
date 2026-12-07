#include <cmath>
#include <iostream>

#include "autograd/Variable.hpp"
#include "autograd/gradcheck.hpp"
#include "core/Random.hpp"
#include "model/Embedding.hpp"
#include "model/LayerNorm.hpp"
#include "model/Linear.hpp"

using namespace at;

static int g_ok = 0, g_fail = 0;
#define CHECK(cond)                                                        \
    do {                                                                   \
        if (cond) ++g_ok;                                                  \
        else { ++g_fail; std::cout << "  ECHEC ligne " << __LINE__ << " : " #cond "\n"; } \
    } while (0)
#define RUN(f) do { std::cout << "[ RUN ] " #f "\n"; f(); } while (0)

using Vars = std::vector<Variable>;

void test_linear_forme() {
    Random rng(1);
    Linear lin(4, 3, rng);
    Variable x(rng.normal_tensor({2, 5, 4}, 0.0f, 1.0f), false);
    Variable y = lin.forward(x);
    CHECK(y.value().shape() == std::vector<int64_t>({2, 5, 3}));
    CHECK(lin.num_params() == 4 * 3 + 3);
}

void test_layernorm_valeurs() {
    LayerNorm ln(4);
    Variable x(Tensor({2, 4}, {1, 2, 3, 4, 10, 20, 30, 40}), false);
    Tensor y = ln.forward(x).value();
    // chaque ligne : moyenne ~0 et variance ~1 (gamma=1, beta=0)
    for (int64_t r = 0; r < 2; ++r) {
        float m = 0, v = 0;
        for (int64_t j = 0; j < 4; ++j) m += y.data()[r * 4 + j];
        m /= 4;
        for (int64_t j = 0; j < 4; ++j) {
            float d = y.data()[r * 4 + j] - m;
            v += d * d;
        }
        v /= 4;
        CHECK(std::fabs(m) < 1e-4f);
        CHECK(std::fabs(v - 1.0f) < 1e-3f);
    }
}

void test_embedding_valeurs() {
    Random rng(2);
    Embedding emb(10, 8, 4, rng);
    Variable y = emb.forward({{3, 3, 7}, {1, 3, 2}});
    CHECK(y.value().shape() == std::vector<int64_t>({2, 3, 4}));
    // même token (3) à des positions différentes -> vecteurs différents
    CHECK(!(y.value()({0, 0, 0}) == y.value()({0, 1, 0})));
    // même token (3) à la même position 1 dans 2 séquences -> mêmes vecteurs
    CHECK(y.value()({0, 1, 2}) == y.value()({1, 1, 2}));
}

void test_embedding_hors_vocab() {
    Random rng(3);
    Embedding emb(10, 8, 4, rng);
    bool threw = false;
    try { emb.forward({{99}}); } catch (const std::out_of_range&) { threw = true; }
    CHECK(threw);
}

// ── Gradient check ──
void test_gc_layernorm() {
    Random rng(4);
    Tensor x = rng.normal_tensor({3, 5}, 0.0f, 1.0f);
    Tensor g = rng.normal_tensor({5}, 1.0f, 0.3f);
    Tensor b = rng.normal_tensor({5}, 0.0f, 0.3f);
    Tensor w = rng.normal_tensor({3, 5}, 0.0f, 1.0f);   // pondération (sinon somme ~constante)
    CHECK(gradcheck([w](const Vars& v) {
        Variable xn = sub(v[0], mean(v[0], -1, true));
        Variable var = mean(mul(xn, xn), -1, true);
        Variable y = add(mul(mul(xn, rsqrt(add_scalar(var, 1e-5f))), v[1]), v[2]);
        return sum(mul(y, Variable(w, false)));
    }, {x, g, b}));
}

void test_gc_layernorm_module() {
    Random rng(5);
    Tensor x = rng.normal_tensor({2, 3, 4}, 0.0f, 1.0f);
    Tensor w = rng.normal_tensor({2, 3, 4}, 0.0f, 1.0f);
    LayerNorm ln(4);
    CHECK(gradcheck([&ln, w](const Vars& v) {
        return sum(mul(ln.forward(v[0]), Variable(w, false)));
    }, {x}));
}

void test_gc_embedding_table() {
    Random rng(6);
    Tensor tok = rng.normal_tensor({6, 3}, 0.0f, 1.0f);
    Tensor w = rng.normal_tensor({2, 3, 3}, 0.0f, 1.0f);
    std::vector<int64_t> flat = {1, 4, 1, 2, 2, 5};      // tokens répétés : accumulation testée
    CHECK(gradcheck([flat, w](const Vars& v) {
        Variable e = gather_rows(v[0], flat).reshape({2, 3, 3});
        return sum(mul(e, Variable(w, false)));
    }, {tok}));
}

void test_gc_linear() {
    Random rng(7);
    Linear lin(4, 3, rng);
    Tensor x = rng.normal_tensor({2, 4}, 0.0f, 1.0f);
    Tensor w = rng.normal_tensor({2, 3}, 0.0f, 1.0f);
    CHECK(gradcheck([&lin, w](const Vars& v) {
        return sum(mul(lin.forward(v[0]), Variable(w, false)));
    }, {x}));
}

// Les paramètres reçoivent bien un gradient après un backward complet
void test_parametres_gradients() {
    Random rng(8);
    Linear lin(3, 2, rng);
    Variable x(rng.normal_tensor({4, 3}, 0.0f, 1.0f), false);
    sum(lin.forward(x)).backward();
    for (const Variable& p : lin.parameters()) CHECK(p.has_grad());
    lin.zero_grad();
    for (const Variable& p : lin.parameters()) CHECK(!p.has_grad());
}

int main() {
    RUN(test_linear_forme);
    RUN(test_layernorm_valeurs);
    RUN(test_embedding_valeurs);
    RUN(test_embedding_hors_vocab);
    RUN(test_gc_layernorm);
    RUN(test_gc_layernorm_module);
    RUN(test_gc_embedding_table);
    RUN(test_gc_linear);
    RUN(test_parametres_gradients);
    std::cout << "\n=== " << g_ok << " OK, " << g_fail << " echec(s) ===\n";
    return g_fail == 0 ? 0 : 1;
}