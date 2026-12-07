#include "data/DataLoader.hpp"

#include <algorithm>
#include <filesystem>
#include <fstream>
#include <sstream>
#include <stdexcept>

namespace fs = std::filesystem;

namespace at {

DataLoader::DataLoader(const std::string& dir, const Tokenizer& tok, float val_fraction) {
    if (!fs::exists(dir) || !fs::is_directory(dir))
        throw std::runtime_error("DataLoader: dossier introuvable : " + dir);

    std::vector<fs::path> files;
    for (const auto& e : fs::directory_iterator(dir))
        if (e.is_regular_file() && e.path().extension() == ".txt")
            files.push_back(e.path());
    std::sort(files.begin(), files.end());
    if (files.empty())
        throw std::runtime_error("DataLoader: aucun .txt dans " + dir);

    for (const auto& p : files) {
        std::ifstream f(p, std::ios::binary);
        if (!f) throw std::runtime_error("DataLoader: lecture impossible : " + p.string());
        std::stringstream ss;
        ss << f.rdbuf();
        auto ids = tok.encode(ss.str(), true, true);
        tokens_.insert(tokens_.end(), ids.begin(), ids.end());
        ++num_files_;
    }
    finalize(val_fraction);
}

DataLoader::DataLoader(std::vector<int64_t> tokens, float val_fraction)
    : tokens_(std::move(tokens)), num_files_(1) {
    finalize(val_fraction);
}

void DataLoader::finalize(float val_fraction) {
    if (val_fraction < 0.0f || val_fraction >= 1.0f)
        throw std::invalid_argument("DataLoader: val_fraction doit etre dans [0,1[");
    const int64_t n = static_cast<int64_t>(tokens_.size());
    const int64_t n_val = static_cast<int64_t>(static_cast<double>(n) * val_fraction);
    split_ = n - n_val;
}

Batch DataLoader::sample(bool validation, int64_t batch, int64_t seq_len, Random& rng) const {
    if (batch <= 0 || seq_len <= 0)
        throw std::invalid_argument("DataLoader::sample: batch et seq_len doivent etre > 0");

    const int64_t begin = validation ? split_ : 0;
    const int64_t end = validation ? static_cast<int64_t>(tokens_.size()) : split_;
    const int64_t span = end - begin;
    if (span < seq_len + 1)
        throw std::runtime_error("DataLoader::sample: pas assez de tokens (" +
                                 std::to_string(span) + ") pour seq_len=" +
                                 std::to_string(seq_len));

    const int64_t n_starts = span - seq_len;  // departs valides : 0 .. span-seq_len-1

    Batch b;
    b.inputs.reserve(static_cast<size_t>(batch));
    b.targets.reserve(static_cast<size_t>(batch * seq_len));
    for (int64_t i = 0; i < batch; ++i) {
        double u = static_cast<double>(rng.uniform(0.0f, 1.0f));
        int64_t start = static_cast<int64_t>(u * static_cast<double>(n_starts));
        if (start >= n_starts) start = n_starts - 1;
        start += begin;
        b.inputs.emplace_back(tokens_.begin() + start, tokens_.begin() + start + seq_len);
        for (int64_t t = 0; t < seq_len; ++t)
            b.targets.push_back(static_cast<int>(tokens_[static_cast<size_t>(start + t + 1)]));
    }
    return b;
}

}  // namespace at