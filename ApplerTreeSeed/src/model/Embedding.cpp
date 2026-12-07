// Embedding.cpp
#include "model/Embedding.hpp"

#include <stdexcept>

namespace at {

Embedding::Embedding(int64_t vocab, int64_t max_len_, int64_t dim_, Random& rng)
    : tok(rng.normal_tensor({vocab, dim_}, 0.0f, 0.02f), true),
      pos(rng.normal_tensor({max_len_, dim_}, 0.0f, 0.02f), true),
      dim(dim_), max_len(max_len_) {}

Variable Embedding::forward(const std::vector<std::vector<int64_t>>& ids) const {
    const int64_t B = static_cast<int64_t>(ids.size());
    if (B == 0) throw std::invalid_argument("Embedding : batch vide");
    const int64_t T = static_cast<int64_t>(ids[0].size());
    if (T > max_len)
        throw std::invalid_argument("Embedding : sequence de " + std::to_string(T) +
                                    " tokens > max_len " + std::to_string(max_len));

    std::vector<int64_t> flat, positions;
    for (const auto& seq : ids) {
        if (static_cast<int64_t>(seq.size()) != T)
            throw std::invalid_argument("Embedding : sequences de longueurs differentes");
        flat.insert(flat.end(), seq.begin(), seq.end());
    }
    for (int64_t t = 0; t < T; ++t) positions.push_back(t);

    Variable e = gather_rows(tok, flat).reshape({B, T, dim});    // [B,T,D]
    Variable p = gather_rows(pos, positions);                    // [T,D]
    return add(e, p);                                            // broadcast sur B
}

std::vector<Variable> Embedding::parameters() const { return {tok, pos}; }

} // namespace at