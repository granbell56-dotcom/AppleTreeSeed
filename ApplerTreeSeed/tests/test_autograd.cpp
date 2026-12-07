#include <cmath>
#include <iostream>

#include "autograd/Variable.hpp"
#include "core/Tensor.hpp"

using namespace at;

static int g_ok = 0, g_fail = 0;
#define CHECK(cond)                                                        \
    do {                                                                   \
        if (cond) ++g_ok;                                                  \
        else { ++g_fail; std::cout << "  ECHEC ligne " << __LINE__ << " : " #cond "\n"; } \
    } while (0)
#define RUN(f) do { std::cout << "[ RUN ] " #f "\n"; f(); } while (0)

static bool near(float a, float b, float tol = 1e-5f) { return std::fabs(a - b) <= tol; }

// y = a*b + a  avec a=3, b=4  ->  dy/da = b+1 = 5 ; dy/db = a = 3
void test_scalaires() {
    Variable a(Tensor({1}, {3.0f}), true);
    Variable b(Tensor({1}, {4.0f}), true);
    Variable y = add(mul(a, b), a);
    CHECK(near(y.value().data()[0], 15.0f));
    y.backward();
    CHECK(near(a.grad().data()[0], 5.0f));
    CHECK(near(b.grad().data()[0], 3.0f));
}

// y = x*x  (x utilisé deux fois : accumulation)  ->  dy/dx = 2x
void test_accumulation() {
    Variable x(Tensor({1}, {5.0f}), true);
    Variable y = mul(x, x);
    y.backward();
    CHECK(near(x.grad().data()[0], 10.0f));
}

// y = a - b  ->  dy/da = 1 ; dy/db = -1
void test_sub() {
    Variable a(Tensor({1}, {7.0f}), true);
    Variable b(Tensor({1}, {2.0f}), true);
    Variable y = sub(a, b);
    CHECK(near(y.value().data()[0], 5.0f));
    y.backward();
    CHECK(near(a.grad().data()[0], 1.0f));
    CHECK(near(b.grad().data()[0], -1.0f));
}

// Vecteurs : y = a*b (élément par élément), gradient initial = ones
void test_vecteur() {
    Variable a(Tensor({3}, {1.0f, 2.0f, 3.0f}), true);
    Variable b(Tensor({3}, {4.0f, 5.0f, 6.0f}), true);
    Variable y = mul(a, b);
    y.backward(Tensor::ones({3}));
    CHECK(a.grad().allclose(Tensor({3}, {4.0f, 5.0f, 6.0f})));   // = b
    CHECK(b.grad().allclose(Tensor({3}, {1.0f, 2.0f, 3.0f})));   // = a
}

// Broadcasting : a [2,3] + b [3]  ->  grad_b = somme sur les 2 lignes
void test_broadcast_add() {
    Variable a(Tensor({2, 3}, {1, 2, 3, 4, 5, 6}), true);
    Variable b(Tensor({3}, {10, 20, 30}), true);
    Variable y = add(a, b);
    CHECK(y.value().allclose(Tensor({2, 3}, {11, 22, 33, 14, 25, 36})));
    y.backward(Tensor::ones({2, 3}));
    CHECK(a.grad().allclose(Tensor::ones({2, 3})));
    CHECK(b.grad().allclose(Tensor({3}, {2.0f, 2.0f, 2.0f})));
}

// Broadcasting mul : a [2,3] * b [1,3]  -> grad_b[j] = somme_i a[i][j]
void test_broadcast_mul() {
    Variable a(Tensor({2, 3}, {1, 2, 3, 4, 5, 6}), true);
    Variable b(Tensor({1, 3}, {2, 2, 2}), true);
    Variable y = mul(a, b);
    y.backward(Tensor::ones({2, 3}));
    CHECK(a.grad().allclose(Tensor({2, 3}, {2, 2, 2, 2, 2, 2})));
    CHECK(b.grad().allclose(Tensor({1, 3}, {5.0f, 7.0f, 9.0f})));
}

// Une variable sans requires_grad ne reçoit pas de gradient
void test_requires_grad() {
    Variable a(Tensor({1}, {2.0f}), true);
    Variable c(Tensor({1}, {10.0f}), false);   // constante
    Variable y = mul(a, c);
    y.backward();
    CHECK(near(a.grad().data()[0], 10.0f));
    CHECK(!c.has_grad());
}

// Deux backward successifs sans zero_grad : les gradients s'additionnent
void test_zero_grad() {
    Variable x(Tensor({1}, {3.0f}), true);
    mul(x, x).backward();
    CHECK(near(x.grad().data()[0], 6.0f));
    x.zero_grad();
    CHECK(!x.has_grad());
    mul(x, x).backward();
    CHECK(near(x.grad().data()[0], 6.0f));
}

int main() {
    RUN(test_scalaires);
    RUN(test_accumulation);
    RUN(test_sub);
    RUN(test_vecteur);
    RUN(test_broadcast_add);
    RUN(test_broadcast_mul);
    RUN(test_requires_grad);
    RUN(test_zero_grad);
    std::cout << "\n=== " << g_ok << " OK, " << g_fail << " echec(s) ===\n";
    return g_fail == 0 ? 0 : 1;
}
