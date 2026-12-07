// Embedding.hpp
#pragma once
#include "core/Random.hpp"
#include "model/Module.hpp"

namespace at {

// Table token -> vecteur (poids du token) + table de positions.
class Embedding : public Module {
public:
    Embedding(int64_t vocab, int64_t max_len, int64_t dim, Random& rng);

    // ids : B séquences de longueur T (toutes de même longueur) -> [B, T, dim]
    Variable forward(const std::vector<std::vector<int64_t>>& ids) const;
    std::vector<Variable> parameters() const override;

    Variable tok;   // [vocab, dim]
    Variable pos;   // [max_len, dim]
    int64_t dim, max_len;
};

} // namespace at