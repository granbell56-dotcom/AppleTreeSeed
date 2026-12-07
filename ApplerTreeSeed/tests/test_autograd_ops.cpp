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

// A [2,2] · B [2,2], loss = sum(C)
// A = [[1,2],[3,4]]  B = [[5,6],[7,8]]
// dA = G·Bᵀ avec G = ones  -> chaque ligne = somme des lignes de B... soit
// dA[i][k] = somme_j B[k][j] -> [[11,15],[11,15]]
// dB[k][j] = somme_i A[i][k] -> [[4,4],[6,6]]
void test_matmul_2d() {
    Variable A(Tensor({2, 2}, {1, 2, 3, 4}), true);
    Variable B(Tensor({2, 2}, {5, 6, 7, 8}), true);
    Variable loss = sum(matmul(A, B));
    CHECK(std::fabs(loss.value().data()[0] - 134.0f) < 1e-4f);   // 19+22+43+50
    loss.backward();
    CHECK(A.grad().allclose(Tensor({2, 2}, {11, 15, 11, 15})));
    CHECK(B.grad().allclose(Tensor({2, 2}, {4, 4, 6, 6})));
}

// X [2,3,2] (batch) · W [2,2] (partagé) : dW doit être re-sommé sur le batch
void test_matmul_batch_broadcast() {
    Variable X(Tensor::ones({2, 3, 2}), true);
    Variable W(Tensor({2, 2}, {1, 2, 3, 4}), true);
    Variable loss = sum(matmul(X, W));
    loss.backward();
    CHECK(X.grad().shape() == std::vector<int64_t>({2, 3, 2}));
    CHECK(W.grad().shape() == std::vector<int64_t>({2, 2}));
    // dW[k][j] = somme sur batch*tokens de X[.,k] = 6 ; partout 6
    CHECK(W.grad().allclose(Tensor::full({2, 2}, 6.0f)));
    // dX[b,t,k] = somme_j W[k][j] -> [3,7]
    CHECK(X.grad()({0, 0, 0}) == 3.0f);
    CHECK(X.grad()({1, 2, 1}) == 7.0f);
}

void test_transpose() {
    Variable a(Tensor({2, 3}, {1, 2, 3, 4, 5, 6}), true);
    Variable t = transpose(a, 0, 1);                     // [3,2]
    // pondération différente par élément pour vérifier le bon placement
    Variable w(Tensor({3, 2}, {1, 10, 100, 1000, 10000, 100000}), false);
    Variable loss = sum(mul(t, w));
    loss.backward();
    // grad_a = transpose(w) = [[1,100,10000],[10,1000,100000]]
    CHECK(a.grad().allclose(Tensor({2, 3}, {1, 100, 10000, 10, 1000, 100000})));
}

void test_sum_mean_global() {
    Variable a(Tensor({2, 3}, {1, 2, 3, 4, 5, 6}), true);
    sum(a).backward();
    CHECK(a.grad().allclose(Tensor::ones({2, 3})));

    Variable b(Tensor({2, 3}, {1, 2, 3, 4, 5, 6}), true);
    mean(b).backward();
    CHECK(b.grad().allclose(Tensor::full({2, 3}, 1.0f / 6.0f)));
}

void test_sum_axis() {
    Variable a(Tensor({2, 3}, {1, 2, 3, 4, 5, 6}), true);
    Variable s = sum(a, 1);                              // [2] : [6, 15]
    CHECK(s.value().allclose(Tensor({2}, {6, 15})));
    Variable w(Tensor({2}, {1, 10}), false);
    sum(mul(s, w)).backward();                           // 1*somme0 + 10*somme1
    CHECK(a.grad().allclose(Tensor({2, 3}, {1, 1, 1, 10, 10, 10})));
}

void test_mean_axis_keepdim() {
    Variable a(Tensor({2, 3}, {1, 2, 3, 4, 5, 6}), true);
    Variable m = mean(a, 1, true);                       // [2,1] : [2, 5]
    CHECK(m.value().allclose(Tensor({2, 1}, {2, 5})));
    sum(m).backward();
    CHECK(a.grad().allclose(Tensor::full({2, 3}, 1.0f / 3.0f)));
}

// Petit "réseau" : y = mean((X·W + b)²-like) pour vérifier l'enchaînement.
// loss = sum( (X·W + b) * (X·W + b) ), X=[1,2], W=[[1],[1]]... cas à 1 sortie
// z = x0*w0 + x1*w1 + b ; loss = z²  ->  dW = 2z·X, db = 2z
void test_chaine() {
    Variable X(Tensor({1, 2}, {2.0f, 3.0f}), false);
    Variable W(Tensor({2, 1}, {1.0f, 2.0f}), true);
    Variable b(Tensor({1}, {1.0f}), true);
    Variable z = add(matmul(X, W), b);                   // 2+6+1 = 9
    Variable loss = sum(mul(z, z));                      // 81
    CHECK(std::fabs(loss.value().data()[0] - 81.0f) < 1e-4f);
    loss.backward();
    CHECK(W.grad().allclose(Tensor({2, 1}, {36.0f, 54.0f})));   // 2*9*[2,3]
    CHECK(b.grad().allclose(Tensor({1}, {18.0f})));
}

int main() {
    RUN(test_matmul_2d);
    RUN(test_matmul_batch_broadcast);
    RUN(test_transpose);
    RUN(test_sum_mean_global);
    RUN(test_sum_axis);
    RUN(test_mean_axis_keepdim);
    RUN(test_chaine);
    std::cout << "\n=== " << g_ok << " OK, " << g_fail << " echec(s) ===\n";
    return g_fail == 0 ? 0 : 1;
}