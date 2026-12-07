#include <iostream>

#include "autograd/Variable.hpp"
#include "autograd/gradcheck.hpp"
#include "core/Random.hpp"
#include "core/Tensor.hpp"

using namespace at;

static int g_ok = 0, g_fail = 0;
#define CHECK(cond)                                                        \
    do {                                                                   \
        if (cond) ++g_ok;                                                  \
        else { ++g_fail; std::cout << "  ECHEC ligne " << __LINE__ << " : " #cond "\n"; } \
    } while (0)
#define RUN(f) do { std::cout << "[ RUN ] " #f "\n"; f(); } while (0)

using Vars = std::vector<Variable>;

// ── Valeurs connues ──
void test_valeurs_relu_softmax() {
    Variable a(Tensor({4}, {-1.0f, 2.0f, 0.0f, 3.0f}), true);
    sum(relu(a)).backward();
    CHECK(a.grad().allclose(Tensor({4}, {0.0f, 1.0f, 0.0f, 1.0f})));

    // softmax : la somme des sorties vaut 1, donc sum(softmax) a un gradient nul
    Variable b(Tensor({2, 3}, {1, 2, 3, 0, 0, 0}), true);
    sum(softmax(b)).backward();
    CHECK(b.grad().allclose(Tensor::zeros({2, 3}), 1e-5f));
}

// ── Gradient check numérique ──
void test_gc_activations() {
    Random rng(1);
    Tensor x = rng.normal_tensor({3, 4}, 0.0f, 1.0f);
    // on éloigne les valeurs de 0 pour éviter le coude de relu
    for (int64_t i = 0; i < x.numel(); ++i)
        if (std::fabs(x.data()[i]) < 0.1f) x.data()[i] += 0.5f;

    CHECK(gradcheck([](const Vars& v) { return sum(relu(v[0])); }, {x}));
    CHECK(gradcheck([](const Vars& v) { return sum(gelu(v[0])); }, {x}));
}

void test_gc_softmax() {
    Random rng(2);
    Tensor x = rng.normal_tensor({2, 5}, 0.0f, 1.0f);
    Tensor w = rng.normal_tensor({2, 5}, 0.0f, 1.0f);
    // pondération w : sans elle, sum(softmax) est constant et le test serait vide
    CHECK(gradcheck([w](const Vars& v) {
        return sum(mul(softmax(v[0]), Variable(w, false)));
    }, {x}));
}

void test_gc_matmul() {
    Random rng(3);
    Tensor a = rng.normal_tensor({2, 3, 4}, 0.0f, 1.0f);
    Tensor b = rng.normal_tensor({4, 5}, 0.0f, 1.0f);
    CHECK(gradcheck([](const Vars& v) { return mean(matmul(v[0], v[1])); }, {a, b}));
}

void test_gc_broadcast_add_mul() {
    Random rng(4);
    Tensor a = rng.normal_tensor({2, 3}, 0.0f, 1.0f);
    Tensor b = rng.normal_tensor({3}, 0.0f, 1.0f);
    CHECK(gradcheck([](const Vars& v) { return sum(mul(add(v[0], v[1]), v[0])); }, {a, b}));
}

void test_gc_transpose_sum_axis() {
    Random rng(5);
    Tensor a = rng.normal_tensor({2, 3, 4}, 0.0f, 1.0f);
    Tensor w = rng.normal_tensor({4, 3}, 0.0f, 1.0f);
    CHECK(gradcheck([w](const Vars& v) {
        Variable t = transpose(v[0], 1, 2);              // [2,4,3]
        Variable s = sum(t, 0);                          // [4,3]
        return sum(mul(s, Variable(w, false)));
    }, {a}));
}

// Mini-MLP complet : gelu(X·W1 + b1)·W2, softmax, pondéré
void test_gc_mini_mlp() {
    Random rng(6);
    Tensor X  = rng.normal_tensor({2, 3}, 0.0f, 1.0f);
    Tensor W1 = rng.normal_tensor({3, 4}, 0.0f, 0.5f);
    Tensor b1 = rng.normal_tensor({4}, 0.0f, 0.5f);
    Tensor W2 = rng.normal_tensor({4, 3}, 0.0f, 0.5f);
    Tensor w  = rng.normal_tensor({2, 3}, 0.0f, 1.0f);
    CHECK(gradcheck([w](const Vars& v) {
        Variable h = gelu(add(matmul(v[0], v[1]), v[2]));
        Variable p = softmax(matmul(h, v[3]));
        return sum(mul(p, Variable(w, false)));
    }, {X, W1, b1, W2}));
}

int main() {
    RUN(test_valeurs_relu_softmax);
    RUN(test_gc_activations);
    RUN(test_gc_softmax);
    RUN(test_gc_matmul);
    RUN(test_gc_broadcast_add_mul);
    RUN(test_gc_transpose_sum_axis);
    RUN(test_gc_mini_mlp);
    std::cout << "\n=== " << g_ok << " OK, " << g_fail << " echec(s) ===\n";
    return g_fail == 0 ? 0 : 1;
}