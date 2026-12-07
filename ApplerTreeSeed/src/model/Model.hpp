#pragma once

#include <cstdint>
#include <vector>

#include "core/Random.hpp"
#include "model/Block.hpp"
#include "model/Embedding.hpp"
#include "model/LayerNorm.hpp"
#include "model/Linear.hpp"

namespace at {

// Configuration d'un modele de langage autoregressif de type GPT.
struct ModelConfig {
    int64_t vocab_size;
    int64_t context_len;
    int64_t d_model;
    int64_t n_heads;
    int64_t n_layers;
    int64_t d_ff;
};

class Model : public Module {
public:
    Model(const ModelConfig& config, Random& rng);

    // ids : [batch, sequence] ; renvoie les logits [batch, sequence, vocabulaire].
    Variable forward(const std::vector<std::vector<int64_t>>& ids) const;
    std::vector<Variable> parameters() const override;

    // Generation gloutonne si temperature vaut 0, sinon echantillonnage softmax.
    // top_k <= 0 desactive le filtrage ; la meme graine reproduit la generation.
    std::vector<int64_t> generate(const std::vector<int64_t>& prompt,
                                  int64_t max_new_tokens,
                                  float temperature = 0.0f,
                                  int64_t top_k = 0,
                                  uint64_t seed = 42) const;

    const ModelConfig& config() const { return config_; }

private:
    static ModelConfig validate_config(const ModelConfig& config);

    ModelConfig config_;
    Embedding embedding_;
    std::vector<Block> blocks_;
    LayerNorm final_norm_;
    Linear head_;
};

} // namespace at
