#include "core/Tensor.hpp"
#include "test_utils.hpp"

using at::Tensor;

void test_construction() {
    Tensor z({2, 3});
    CHECK(z.ndim() == 2);
    CHECK(z.numel() == 6);
    CHECK(z.dim(0) == 2 && z.dim(1) == 3 && z.dim(-1) == 3); 
    for (int i = 0; i < 6; ++i) CHECK(z.data()[i] == 0.0f);

    Tensor o = Tensor::ones({4});
    CHECK(o.numel() == 4 && o.data()[3] == 1.0f);

    Tensor f = Tensor::full({2, 2}, 7.5f);
    CHECK(f({1, 1}) == 7.5f);

    CHECK_THROWS(Tensor({2, 2}, std::vector<float>{1, 2, 3}));  // mauvais nb de valeurs
}

void test_strides_et_acces() {
    // 2x3 row-major : [[1,2,3],[4,5,6]]
    Tensor t({2, 3}, std::vector<float>{1, 2, 3, 4, 5, 6});
    CHECK(t.strides()[0] == 3 && t.strides()[1] == 1);
    CHECK(t({0, 0}) == 1 && t({0, 2}) == 3);
    CHECK(t({1, 0}) == 4 && t({1, 2}) == 6);

    t({1, 1}) = 50.0f;
    CHECK(t.data()[4] == 50.0f);

    // 3D : strides [12, 4, 1] pour shape [2,3,4]
    Tensor c({2, 3, 4});
    CHECK(c.strides()[0] == 12 && c.strides()[1] == 4 && c.strides()[2] == 1);

    CHECK_THROWS(t({2, 0}));      // hors bornes
    CHECK_THROWS(t({0}));         // mauvais nombre d'indices
    CHECK_THROWS(t({-1, 0}));     // indice negatif
}

void test_add_sub_mul() {
    Tensor a({2, 2}, std::vector<float>{1, 2, 3, 4});
    Tensor b({2, 2}, std::vector<float>{10, 20, 30, 40});

    CHECK((a + b).allclose(Tensor({2, 2}, std::vector<float>{11, 22, 33, 44})));
    CHECK((b - a).allclose(Tensor({2, 2}, std::vector<float>{9, 18, 27, 36})));
    CHECK((a * b).allclose(Tensor({2, 2}, std::vector<float>{10, 40, 90, 160})));
    CHECK((a * 2.0f).allclose(Tensor({2, 2}, std::vector<float>{2, 4, 6, 8})));
    CHECK((a + 1.0f).allclose(Tensor({2, 2}, std::vector<float>{2, 3, 4, 5})));

    Tensor c({3});
    CHECK_THROWS(a + c);          // shapes incompatibles
}

void test_clone_et_reshape() {
    Tensor a({2, 3}, std::vector<float>{1, 2, 3, 4, 5, 6});

    // clone = copie profonde
    Tensor c = a.clone();
    c({0, 0}) = 99.0f;
    CHECK(a({0, 0}) == 1.0f);

    // reshape = partage du stockage
    Tensor r = a.reshape({3, 2});
    CHECK(r.dim(0) == 3 && r.dim(1) == 2);
    CHECK(r({2, 1}) == 6.0f);
    r({0, 0}) = 42.0f;
    CHECK(a({0, 0}) == 42.0f);

    // dimension deduite avec -1
    Tensor d = a.reshape({-1});
    CHECK(d.ndim() == 1 && d.numel() == 6);
    Tensor e = a.reshape({2, -1});
    CHECK(e.dim(1) == 3);

    CHECK_THROWS(a.reshape({4, 2}));    // 8 != 6
    CHECK_THROWS(a.reshape({-1, -1}));  // deux inconnues
}

void test_fill_allclose() {
    Tensor a({3});
    a.fill(2.0f);
    CHECK(a.allclose(Tensor::full({3}, 2.0f)));
    CHECK(!a.allclose(Tensor::full({3}, 2.1f)));
    CHECK(!a.allclose(Tensor::full({4}, 2.0f)));   // shapes differentes
}

int main() {
    RUN_TEST(test_construction);
    RUN_TEST(test_strides_et_acces);
    RUN_TEST(test_add_sub_mul);
    RUN_TEST(test_clone_et_reshape);
    RUN_TEST(test_fill_allclose);
    return TEST_SUMMARY();
}