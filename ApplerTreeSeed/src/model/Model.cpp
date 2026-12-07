#include "model/Model.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <random>
#include <stdexcept>
#include <utility>
#include <vector>

namespace at {

ModelConfig Model::validate_config(const ModelConfig& config) {
    if (config.vocab_size <= 0 || config.context_len <= 0 || config.d_model <= 0 ||
        config.n_heads <= 0 || config.n_layers <= 0 || config.d_ff <= 0)
        throw std::invalid_argument("Model : toutes les dimensions doivent etre positives");
    if (config.d_model % config.n_heads != 0)
        throw std::invalid_argument("Model : d_model doit etre divisible par n_heads");
    return config;
}

Model::Model(const ModelConfig& config, Random& rng)
    : config_(validate_config(config)),
      embedding_(config_.vocab_size, config_.context_len, config_.d_model, rng),
      final_norm_(config_.d_model),
      head_(config_.d_model, config_.vocab_size, rng) {
    blocks_.reserve(static_cast<size_t>(config_.n_layers));
    for (int64_t i = 0; i < config_.n_layers; ++i)
        blocks_.emplace_back(config_.d_model, config_.n_heads, rng, true, config_.d_ff);
}

Variable Model::forward(const std::vector<std::vector<int64_t>>& ids) const {
    if (ids.empty() || ids[0].empty())
        throw std::invalid_argument("Model::forward : batch et sequence doivent etre non vides");
    Variable x = embedding_.forward(ids);
    for (const Block& block : blocks_) x = block.forward(x);
    return head_.forward(final_norm_.forward(x));
}

std::vector<Variable> Model::parameters() const {
    std::vector<Variable> result = embedding_.parameters();
    for (const Block& block : blocks_) {
        const std::vector<Variable> p = block.parameters();
        result.insert(result.end(), p.begin(), p.end());
    }
    const std::vector<Variable> norm = final_norm_.parameters();
    result.insert(result.end(), norm.begin(), norm.end());
    const std::vector<Variable> output = head_.parameters();
    result.insert(result.end(), output.begin(), output.end());
    return result;
}

std::vector<int64_t> Model::generate(const std::vector<int64_t>& prompt,
                                     int64_t max_new_tokens,
                                     float temperature,
                                     int64_t top_k,
                                     uint64_t seed) const {
    if (prompt.empty()) throw std::invalid_argument("Model::generate : prompt vide");
    if (max_new_tokens < 0) throw std::invalid_argument("Model::generate : nombre de tokens negatif");
    if (temperature < 0.0f) throw std::invalid_argument("Model::generate : temperature negative");
    if (top_k < 0) throw std::invalid_argument("Model::generate : top_k negatif");
    for (int64_t id : prompt)
        if (id < 0 || id >= config_.vocab_size)
            throw std::out_of_range("Model::generate : token hors vocabulaire");

    if (static_cast<int64_t>(prompt.size()) > config_.context_len)
        throw std::invalid_argument("Model::generate : prompt plus long que context_len");
    std::vector<int64_t> result = prompt;
    std::mt19937_64 rng(seed);
    for (int64_t step = 0; step < max_new_tokens; ++step) {
        const size_t begin = result.size() > static_cast<size_t>(config_.context_len)
                                 ? result.size() - static_cast<size_t>(config_.context_len)
                                 : 0;
        std::vector<int64_t> context(result.begin() + static_cast<std::ptrdiff_t>(begin),
                                     result.end());
        const Tensor logits = forward({context}).value();
        const int64_t vocab = config_.vocab_size;
        const int64_t offset = (static_cast<int64_t>(context.size()) - 1) * vocab;
        std::vector<int64_t> candidates(static_cast<size_t>(vocab));
        for (int64_t i = 0; i < vocab; ++i) candidates[static_cast<size_t>(i)] = i;
        if (temperature == 0.0f) {
            int64_t best = 0;
            for (int64_t i = 1; i < vocab; ++i)
                if (logits.data()[offset + i] > logits.data()[offset + best]) best = i;
            result.push_back(best);
            continue;
        }
        if (top_k > 0 && top_k < vocab) {
            std::partial_sort(candidates.begin(), candidates.begin() + static_cast<std::ptrdiff_t>(top_k),
                              candidates.end(), [&](int64_t a, int64_t b) {
                                  return logits.data()[offset + a] > logits.data()[offset + b];
                              });
            candidates.resize(static_cast<size_t>(top_k));
        }
        float maximum = logits.data()[offset + candidates[0]] / temperature;
        for (int64_t id : candidates)
            maximum = std::max(maximum, logits.data()[offset + id] / temperature);
        std::vector<double> weights;
        weights.reserve(candidates.size());
        for (int64_t id : candidates)
            weights.push_back(std::exp(static_cast<double>(logits.data()[offset + id] / temperature - maximum)));
        std::discrete_distribution<size_t> distribution(weights.begin(), weights.end());
        result.push_back(candidates[distribution(rng)]);
    }
    return result;
}

} // namespace at
