#pragma once
#include <cstdint>
#include <string>
#include <vector>

#include "core/Random.hpp"
#include "tokenizer/Tokenizer.hpp"

namespace at {

struct Batch {
    std::vector<std::vector<int64_t>> inputs;  // [batch][seq]
    std::vector<int> targets;                  // aplati [batch*seq], decale d'un cran
};

class DataLoader {
public:
    // Lit tous les .txt de `dir` (ordre alphabetique), BOS/EOS autour de chaque fichier.
    // val_fraction : part finale du flux reservee a la validation.
    DataLoader(const std::string& dir, const Tokenizer& tok, float val_fraction = 0.1f);

    // Construit directement depuis un flux d'ids (tests).
    DataLoader(std::vector<int64_t> tokens, float val_fraction);

    // Tire `batch` fenetres aleatoires de `seq_len` tokens (+1 pour la cible).
    Batch sample(bool validation, int64_t batch, int64_t seq_len, Random& rng) const;

    int64_t train_size() const { return split_; }
    int64_t val_size() const { return static_cast<int64_t>(tokens_.size()) - split_; }
    int64_t total_size() const { return static_cast<int64_t>(tokens_.size()); }
    int64_t num_files() const { return num_files_; }

private:
    void finalize(float val_fraction);

    std::vector<int64_t> tokens_;
    int64_t split_ = 0;
    int64_t num_files_ = 0;
};

}  // namespace at