#include <cmath>
#include <iostream>
#include <vector>

#include "autograd/Variable.hpp"
#include "autograd/gradcheck.hpp"
#include "training/Loss.hpp"
#include "test_utils.hpp"

using namespace at;
using Vars = std::vector<Variable>;

static void test_uniform_values_and_gradient() {
    Variable logits(Tensor({2, 3, 4}, 0.0f), true);
    const std::vector<int> targets = {0, 1, 2, 3, 0, 1};
    Variable loss = cross_entropy(logits, targets);
    CHECK_NEAR(loss.value().data()[0], std::log(4.0), 1e-6);
    loss.backward();
    CHECK(logits.grad().shape() == logits.value().shape());
    CHECK_NEAR(logits.grad().data()[0], -3.0 / 24.0, 1e-6);
    CHECK_NEAR(logits.grad().data()[1], 1.0 / 24.0, 1e-6);
}

static void test_numerical_stability_and_validation() {
    Variable logits(Tensor({2, 3}, {10000.0f, 9999.0f, 9998.0f,
                                   -10000.0f, -9998.0f, -9999.0f}), true);
    Variable loss = cross_entropy(logits, {0, 1});
    CHECK(std::isfinite(loss.value().data()[0]));
    CHECK_THROWS(cross_entropy(logits, {0}));
    CHECK_THROWS(cross_entropy(logits, {0, 3}));
}

static void test_gradcheck() {
    Tensor x({2, 4}, {0.3f, -0.7f, 1.1f, 0.2f, -0.4f, 0.8f, 0.1f, -0.2f});
    CHECK(gradcheck([](const Vars& vars) {
        return cross_entropy(vars[0], {2, 0});
    }, {x}, 1e-3f, 2e-2f, false));
}

int main() {
    RUN_TEST(test_uniform_values_and_gradient);
    RUN_TEST(test_numerical_stability_and_validation);
    RUN_TEST(test_gradcheck);
    return TEST_SUMMARY();
}
