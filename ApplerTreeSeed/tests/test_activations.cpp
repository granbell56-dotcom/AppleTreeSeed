#include "core/Tensor.hpp"
#include "core/activations.hpp"
#include "core/Random.hpp"
#include <cmath>
#include <cstdio>

using namespace at;
static int g_ok = 0, g_fail = 0;
#define CHECK(c) do { if (c) ++g_ok; else { ++g_fail; \
    std::printf("  ECHEC ligne %d : %s\n", __LINE__, #c); } } while (0)
#define NEAR(a, b, t) CHECK(std::fabs((a) - (b)) < (t))

static void test_relu() {
    std::printf("[ RUN ] test_relu\n");
    Tensor x({3}, {-1.0f, 0.0f, 2.0f});
    CHECK(relu(x).allclose(Tensor({3}, {0.0f, 0.0f, 2.0f})));
    CHECK(x.data()[0] == -1.0f); // l'entrée n'est pas modifiée
}

static void test_gelu() {
    std::printf("[ RUN ] test_gelu\n");
    Tensor y = gelu(Tensor({3}, {0.0f, 1.0f, -1.0f}));
    NEAR(y.data()[0], 0.0f, 1e-6f);
    NEAR(y.data()[1], 0.841192f, 1e-4f);
    NEAR(y.data()[2], -0.158808f, 1e-4f);
}

static void test_softmax() {
    std::printf("[ RUN ] test_softmax\n");
    Tensor y = softmax(Tensor({1, 3}, {1.0f, 2.0f, 3.0f}));
    CHECK(y.allclose(Tensor({1, 3}, {0.0900306f, 0.2447285f, 0.6652410f}), 1e-5f));

    // chaque ligne somme à 1
    Tensor z = softmax(Tensor({2, 2}, {0.0f, 0.0f, 5.0f, -5.0f}));
    NEAR(z.data()[0] + z.data()[1], 1.0f, 1e-6f);
    NEAR(z.data()[2] + z.data()[3], 1.0f, 1e-6f);
    NEAR(z.data()[0], 0.5f, 1e-6f);

    // stabilité : grandes valeurs => pas de inf/NaN, même résultat
    Tensor big = softmax(Tensor({3}, {1000.0f, 1001.0f, 1002.0f}));
    CHECK(big.allclose(Tensor({3}, {0.0900306f, 0.2447285f, 0.6652410f}), 1e-5f));
}

static void test_random() {
    std::printf("[ RUN ] test_random\n");
    Random r1(123), r2(123);
    CHECK(r1.normal_tensor({4, 4}, 0, 1).allclose(r2.normal_tensor({4, 4}, 0, 1), 0.0f + 1e-12f));

    Random r(7);
    Tensor w = r.xavier_uniform(256, 128);
    CHECK(w.dim(0) == 256 && w.dim(1) == 128);
    float l = std::sqrt(6.0f / 384.0f);
    bool in = true;
    for (int64_t i = 0; i < w.numel(); ++i) if (std::fabs(w.data()[i]) > l) in = false;
    CHECK(in);

    Tensor h = r.he_normal(512, 512);
    double m = 0, v = 0;
    for (int64_t i = 0; i < h.numel(); ++i) m += h.data()[i];
    m /= h.numel();
    for (int64_t i = 0; i < h.numel(); ++i) v += (h.data()[i] - m) * (h.data()[i] - m);
    double sd = std::sqrt(v / h.numel()), expect = std::sqrt(2.0 / 512.0);
    NEAR(m, 0.0, 0.005);
    CHECK(std::fabs(sd - expect) / expect < 0.05); // écart < 5 %
}

int main() {
    test_relu(); test_gelu(); test_softmax(); test_random();
    std::printf("\n=== %d OK, %d echec(s) ===\n", g_ok, g_fail);
    return g_fail ? 1 : 0;
}