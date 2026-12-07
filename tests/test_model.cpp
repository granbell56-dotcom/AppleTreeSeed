#include <cmath>
#include <cstdint>
#include <iostream>
#include <stdexcept>
#include <vector>

#include "autograd/Variable.hpp"
#include "autograd/gradcheck.hpp"
#include "core/Random.hpp"
#include "model/Model.hpp"

using namespace at;
using Vars = std::vector<Variable>;
static int ok = 0, fail = 0;
#define CHECK(c) do { if (c) ++ok; else { ++fail; std::cerr << "FAIL ligne " << __LINE__ << " : " #c "\n"; } } while (0)

static Variable linear(const Variable& x, const Variable& w, const Variable& b) {
    return add(matmul(x, w), b);
}
static Variable layer_norm(const Variable& x, const Variable& gamma, const Variable& beta) {
    Variable centered = sub(x, mean(x, -1, true));
    Variable inv = rsqrt(add_scalar(mean(mul(centered, centered), -1, true), 1e-5f));
    return add(mul(mul(centered, inv), gamma), beta);
}
static Variable functional_model(const Vars& v, const std::vector<std::vector<int64_t>>& ids,
                                const ModelConfig& cfg) {
    const int64_t batch = static_cast<int64_t>(ids.size());
    const int64_t seq = static_cast<int64_t>(ids[0].size());
    std::vector<int64_t> flat, positions;
    for (const auto& row : ids) flat.insert(flat.end(), row.begin(), row.end());
    for (int64_t t = 0; t < seq; ++t) positions.push_back(t);
    Variable x = add(gather_rows(v[0], flat).reshape({batch, seq, cfg.d_model}),
                     gather_rows(v[1], positions));
    size_t i = 2;
    for (int64_t layer = 0; layer < cfg.n_layers; ++layer) {
        const Variable gamma1 = v[i++];
        const Variable beta1 = v[i++];
        Variable n1 = layer_norm(x, gamma1, beta1);
        Variable projections[3];
        for (int p = 0; p < 3; ++p) {
            const Variable weight = v[i++];
            const Variable bias = v[i++];
            projections[p] = linear(n1, weight, bias);
        }
        const int64_t head_dim = cfg.d_model / cfg.n_heads;
        auto split = [&](const Variable& z) {
            return transpose(z.reshape({batch, seq, cfg.n_heads, head_dim}), 1, 2);
        };
        Variable q = split(projections[0]), k = split(projections[1]), value = split(projections[2]);
        Variable scores = scale(matmul(q, transpose(k, -1, -2)),
                                1.0f / std::sqrt(static_cast<float>(head_dim)));
        Variable joined = transpose(matmul(softmax(causal_mask(scores)), value), 1, 2)
                              .reshape({batch, seq, cfg.d_model});
        const Variable out_weight = v[i++];
        const Variable out_bias = v[i++];
        Variable attended = linear(joined, out_weight, out_bias);
        x = add(x, attended);
        const Variable gamma2 = v[i++];
        const Variable beta2 = v[i++];
        Variable n2 = layer_norm(x, gamma2, beta2);
        const Variable ff1_weight = v[i++];
        const Variable ff1_bias = v[i++];
        Variable ff = gelu(linear(n2, ff1_weight, ff1_bias));
        const Variable ff2_weight = v[i++];
        const Variable ff2_bias = v[i++];
        ff = linear(ff, ff2_weight, ff2_bias);
        x = add(x, ff);
    }
    const Variable final_gamma = v[i++];
    const Variable final_beta = v[i++];
    x = layer_norm(x, final_gamma, final_beta);
    const Variable head_weight = v[i++];
    const Variable head_bias = v[i++];
    return linear(x, head_weight, head_bias);
}

int main() {
    const ModelConfig cfg{5, 4, 2, 1, 1, 3};
    Random rng(101);
    Model model(cfg, rng);
    CHECK(model.forward({{0, 1, 2}, {2, 3, 4}}).value().shape() == std::vector<int64_t>({2, 3, 5}));
    CHECK(model.forward({{1}}).value().shape() == std::vector<int64_t>({1, 1, 5}));
    const int64_t block_params = 4 * cfg.d_model * cfg.d_model +
                                 2 * cfg.d_model * cfg.d_ff + cfg.d_ff +
                                 9 * cfg.d_model;
    const int64_t expected = cfg.vocab_size * cfg.d_model + cfg.context_len * cfg.d_model +
                             cfg.n_layers * block_params + 2 * cfg.d_model +
                             cfg.d_model * cfg.vocab_size + cfg.vocab_size;
    CHECK(model.num_params() == expected);
    CHECK(static_cast<int64_t>(model.parameters().size()) == 2 + 16 + 2 + 2);

    // Modifier un token futur ne doit pas affecter les logits precedents.
    Tensor a = model.forward({{0, 1, 2}}).value();
    Tensor b = model.forward({{0, 1, 4}}).value();
    for (int64_t t = 0; t < 2; ++t)
        for (int64_t v = 0; v < cfg.vocab_size; ++v)
            CHECK(std::fabs(a.data()[t * cfg.vocab_size + v] -
                            b.data()[t * cfg.vocab_size + v]) < 1e-5f);

    // Gradcheck numerique de l'ensemble du petit modele, parametres compris.
    std::vector<Tensor> inputs;
    for (const Variable& p : model.parameters()) inputs.push_back(p.value());
    const std::vector<std::vector<int64_t>> ids = {{0, 2}};
    Tensor weights = rng.normal_tensor({1, 2, cfg.vocab_size}, 0.0f, 0.4f);
    CHECK(gradcheck([&](const Vars& vars) {
        return sum(mul(functional_model(vars, ids, cfg), Variable(weights, false)));
    }, inputs, 2e-3f, 7e-2f, false));

    sum(model.forward({{0, 2}})).backward();
    for (const Variable& p : model.parameters()) CHECK(p.has_grad());
    model.zero_grad();
    for (const Variable& p : model.parameters()) CHECK(!p.has_grad());

    const auto greedy = model.generate({1, 2}, 5);
    CHECK(greedy.size() == 7);
    for (int64_t id : greedy) CHECK(id >= 0 && id < cfg.vocab_size);
    const auto sampled_a = model.generate({1, 2}, 8, 0.8f, 3, 77);
    const auto sampled_b = model.generate({1, 2}, 8, 0.8f, 3, 77);
    CHECK(sampled_a == sampled_b);
    bool bad_prompt = false;
    try { model.generate({}, 1); } catch (const std::invalid_argument&) { bad_prompt = true; }
    CHECK(bad_prompt);

    std::cout << ok << " OK, " << fail << " echec(s)\n";
    return fail ? 1 : 0;
}
