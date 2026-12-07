#include <cstdint>
#include <vector>

#include "core/Tensor.hpp"
#include "core/ops.hpp"
#include "test_utils.hpp"

using at::Tensor;

// Raccourci : T({2,2}, {1,2,3,4})
static Tensor T(const std::vector<int64_t>& shape, const std::vector<float>& values) {
    return Tensor(shape, values);
}

void test_matmul_2d() {
    // [[1,2],[3,4]] x [[5,6],[7,8]] = [[19,22],[43,50]]
    Tensor a = T({2, 2}, {1, 2, 3, 4});
    Tensor b = T({2, 2}, {5, 6, 7, 8});
    Tensor attendu = T({2, 2}, {19, 22, 43, 50});
    CHECK(at::matmul(a, b).allclose(attendu));

    // 2x3 x 3x2 -> 2x2 : [[58,64],[139,154]]
    Tensor c = T({2, 3}, {1, 2, 3, 4, 5, 6});
    Tensor d = T({3, 2}, {7, 8, 9, 10, 11, 12});
    Tensor r = at::matmul(c, d);
    CHECK(r.ndim() == 2 && r.dim(0) == 2 && r.dim(1) == 2);
    Tensor attendu2 = T({2, 2}, {58, 64, 139, 154});
    CHECK(r.allclose(attendu2));

    // Identite : A x I = A
    Tensor id = T({2, 2}, {1, 0, 0, 1});
    CHECK(at::matmul(a, id).allclose(a));
    CHECK(at::matmul(id, a).allclose(a));

    CHECK_THROWS(at::matmul(c, c));              // [2,3] x [2,3] : 3 != 2
    Tensor v = T({2}, {1, 2});
    CHECK_THROWS(at::matmul(a, v));              // 1-D non supporte
}

void test_matmul_batch() {
    // a : 2 matrices 2x2 -> [[1,2],[3,4]] et [[0,1],[1,0]]
    Tensor a = T({2, 2, 2}, {1, 2, 3, 4, 0, 1, 1, 0});
    Tensor w = T({2, 2}, {5, 6, 7, 8});

    // [B,M,K] x [K,N] : la meme matrice w pour tout le batch
    Tensor r1 = at::matmul(a, w);
    CHECK(r1.ndim() == 3 && r1.dim(0) == 2 && r1.dim(1) == 2 && r1.dim(2) == 2);
    Tensor attendu1 = T({2, 2, 2}, {19, 22, 43, 50, 7, 8, 5, 6});
    CHECK(r1.allclose(attendu1));

    // [B,M,K] x [B,K,N] : une matrice differente par element du batch
    Tensor b = T({2, 2, 2}, {5, 6, 7, 8, 1, 0, 0, 1});
    Tensor attendu2 = T({2, 2, 2}, {19, 22, 43, 50, 0, 1, 1, 0});
    CHECK(at::matmul(a, b).allclose(attendu2));

    // Cas "Linear" : [B,T,D] x [D,E] avec B=2, T=3, D=4, E=5
    Tensor x = Tensor::ones({2, 3, 4});
    Tensor lin = Tensor::ones({4, 5});
    Tensor y = at::matmul(x, lin);
    CHECK(y.dim(0) == 2 && y.dim(1) == 3 && y.dim(2) == 5);
    CHECK(y.allclose(Tensor::full({2, 3, 5}, 4.0f)));

    Tensor bad = Tensor::ones({3, 2, 2});
    CHECK_THROWS(at::matmul(a, bad));            // batch 2 contre batch 3
}

void test_transpose() {
    // [[1,2,3],[4,5,6]] -> [[1,4],[2,5],[3,6]]
    Tensor a = T({2, 3}, {1, 2, 3, 4, 5, 6});
    Tensor t = at::transpose(a, 0, 1);
    CHECK(t.dim(0) == 3 && t.dim(1) == 2);
    Tensor attendu = T({3, 2}, {1, 4, 2, 5, 3, 6});
    CHECK(t.allclose(attendu));

    // C'est une copie : modifier t ne touche pas a
    t({0, 0}) = 99.0f;
    CHECK(a({0, 0}) == 1.0f);

    // Axes negatifs + double transposition = original
    CHECK(at::transpose(a, -1, -2).allclose(attendu));
    CHECK(at::transpose(at::transpose(a, 0, 1), 0, 1).allclose(a));

    // 3D : shape [2,3,4], valeurs 0..23, on echange les axes 1 et 2
    std::vector<float> v(24);
    for (int i = 0; i < 24; ++i) v[static_cast<size_t>(i)] = static_cast<float>(i);
    Tensor c = T({2, 3, 4}, v);
    Tensor ct = at::transpose(c, 1, 2);
    CHECK(ct.dim(0) == 2 && ct.dim(1) == 4 && ct.dim(2) == 3);
    CHECK(ct({0, 1, 2}) == 9.0f);                // = c(0,2,1) = 2*4 + 1
    CHECK(ct({1, 0, 1}) == 16.0f);               // = c(1,1,0) = 12 + 4
    CHECK(ct({1, 3, 2}) == 23.0f);               // = c(1,2,3) = 12 + 8 + 3

    // Meme axe deux fois = simple copie
    CHECK(at::transpose(c, 1, 1).allclose(c));

    CHECK_THROWS(at::transpose(a, 0, 5));
    CHECK_THROWS(at::transpose(a, -3, 0));
}

void test_sum_mean() {
    // [[1,2,3],[4,5,6]]
    Tensor a = T({2, 3}, {1, 2, 3, 4, 5, 6});

    Tensor s = at::sum(a);
    CHECK(s.ndim() == 1 && s.numel() == 1);
    CHECK_NEAR(s.data()[0], 21.0, 1e-6);

    Tensor s0 = at::sum(a, 0);                   // somme des lignes -> [5,7,9]
    CHECK(s0.ndim() == 1 && s0.dim(0) == 3);
    CHECK(s0.allclose(T({3}, {5, 7, 9})));

    Tensor s1 = at::sum(a, 1);                   // somme des colonnes -> [6,15]
    CHECK(s1.allclose(T({2}, {6, 15})));
    CHECK(at::sum(a, -1).allclose(s1));

    Tensor sk = at::sum(a, 1, true);             // keepdim -> shape [2,1]
    CHECK(sk.ndim() == 2 && sk.dim(0) == 2 && sk.dim(1) == 1);
    CHECK(sk.allclose(T({2, 1}, {6, 15})));

    CHECK_NEAR(at::mean(a).data()[0], 3.5, 1e-6);
    CHECK(at::mean(a, 0).allclose(T({3}, {2.5f, 3.5f, 4.5f})));
    CHECK(at::mean(a, 1).allclose(T({2}, {2, 5})));
    Tensor mk = at::mean(a, 0, true);
    CHECK(mk.dim(0) == 1 && mk.dim(1) == 3);

    // 1-D : reduire le seul axe donne un tenseur [1]
    Tensor v = T({3}, {1, 2, 3});
    Tensor sv = at::sum(v, 0);
    CHECK(sv.numel() == 1);
    CHECK_NEAR(sv.data()[0], 6.0, 1e-6);

    CHECK_THROWS(at::sum(a, 2));
    CHECK_THROWS(at::mean(a, -3));
}

void test_broadcast() {
    std::vector<int64_t> bs = at::broadcast_shapes({2, 1}, {3});
    CHECK(bs.size() == 2 && bs[0] == 2 && bs[1] == 3);
    CHECK_THROWS(at::broadcast_shapes({2, 3}, {2}));

    // [2,3] + [3] : le vecteur est ajoute a chaque ligne
    Tensor a = T({2, 3}, {1, 2, 3, 4, 5, 6});
    Tensor b = T({3}, {10, 20, 30});
    CHECK(at::add(a, b).allclose(T({2, 3}, {11, 22, 33, 14, 25, 36})));
    CHECK(at::add(b, a).allclose(T({2, 3}, {11, 22, 33, 14, 25, 36})));

    // [2,1] + [1,3] -> [2,3]
    Tensor col = T({2, 1}, {1, 2});
    Tensor row = T({1, 3}, {10, 20, 30});
    Tensor cr = at::add(col, row);
    CHECK(cr.dim(0) == 2 && cr.dim(1) == 3);
    CHECK(cr.allclose(T({2, 3}, {11, 21, 31, 12, 22, 32})));

    // Cas "biais" : [B,T,D] + [D]
    Tensor x = Tensor::ones({2, 3, 4});
    Tensor bias = T({4}, {1, 2, 3, 4});
    Tensor y = at::add(x, bias);
    CHECK(y.ndim() == 3 && y.dim(0) == 2 && y.dim(1) == 3 && y.dim(2) == 4);
    CHECK(y({0, 0, 0}) == 2.0f && y({0, 0, 3}) == 5.0f);
    CHECK(y({1, 2, 1}) == 3.0f && y({1, 2, 3}) == 5.0f);

    // sub et mul
    CHECK(at::sub(a, T({3}, {1, 1, 1})).allclose(T({2, 3}, {0, 1, 2, 3, 4, 5})));
    CHECK(at::mul(a, T({2, 1}, {2, 10})).allclose(T({2, 3}, {2, 4, 6, 40, 50, 60})));

    // Memes shapes : meme resultat que l'operateur +
    CHECK(at::add(a, a).allclose(a + a));

    CHECK_THROWS(at::add(a, T({2}, {1, 2})));    // [2,3] + [2] incompatible
}

int main() {
    RUN_TEST(test_matmul_2d);
    RUN_TEST(test_matmul_batch);
    RUN_TEST(test_transpose);
    RUN_TEST(test_sum_mean);
    RUN_TEST(test_broadcast);
    return TEST_SUMMARY();
}