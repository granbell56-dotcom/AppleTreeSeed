#include "training/Checkpoint.hpp"

#include <cstring>
#include <filesystem>
#include <fstream>
#include <stdexcept>
#include <vector>

namespace at {

static const char MAGIC[4] = {'A', 'T', 'S', 'D'};
static const int32_t VERSION = 1;

void save_checkpoint(const Model& model, const std::string& path) {
    const std::filesystem::path p(path);
    if (p.has_parent_path()) std::filesystem::create_directories(p.parent_path());

    std::ofstream f(path, std::ios::binary);
    if (!f) throw std::runtime_error("save_checkpoint: ecriture impossible : " + path);

    f.write(MAGIC, 4);
    f.write(reinterpret_cast<const char*>(&VERSION), sizeof(VERSION));

    const ModelConfig& c = model.config();
    const int64_t cfg[6] = {c.vocab_size, c.context_len, c.d_model,
                            c.n_heads, c.n_layers, c.d_ff};
    f.write(reinterpret_cast<const char*>(cfg), sizeof(cfg));

    const std::vector<Variable> params = model.parameters();
    const int64_t n_params = static_cast<int64_t>(params.size());
    f.write(reinterpret_cast<const char*>(&n_params), sizeof(n_params));

    for (const Variable& v : params) {
        const Tensor& t = v.value();
        const int64_t n = t.numel();
        f.write(reinterpret_cast<const char*>(&n), sizeof(n));
        f.write(reinterpret_cast<const char*>(t.data()),
                static_cast<std::streamsize>(n * sizeof(float)));
    }
    if (!f) throw std::runtime_error("save_checkpoint: erreur d'ecriture : " + path);
}

void load_checkpoint(Model& model, const std::string& path) {
    std::ifstream f(path, std::ios::binary);
    if (!f) throw std::runtime_error("load_checkpoint: fichier introuvable : " + path);

    char magic[4];
    int32_t version = 0;
    f.read(magic, 4);
    f.read(reinterpret_cast<char*>(&version), sizeof(version));
    if (!f || std::memcmp(magic, MAGIC, 4) != 0)
        throw std::runtime_error("load_checkpoint: format invalide");
    if (version != VERSION)
        throw std::runtime_error("load_checkpoint: version non supportee");

    int64_t cfg[6];
    f.read(reinterpret_cast<char*>(cfg), sizeof(cfg));
    const ModelConfig& c = model.config();
    const int64_t expected[6] = {c.vocab_size, c.context_len, c.d_model,
                                 c.n_heads, c.n_layers, c.d_ff};
    for (int i = 0; i < 6; ++i)
        if (cfg[i] != expected[i])
            throw std::runtime_error("load_checkpoint: configuration du modele differente");

    int64_t n_params = 0;
    f.read(reinterpret_cast<char*>(&n_params), sizeof(n_params));
    std::vector<Variable> params = model.parameters();
    if (!f || n_params != static_cast<int64_t>(params.size()))
        throw std::runtime_error("load_checkpoint: nombre de parametres different");

    for (Variable& v : params) {
        int64_t n = 0;
        f.read(reinterpret_cast<char*>(&n), sizeof(n));
        Tensor& t = v.value();
        if (!f || n != t.numel())
            throw std::runtime_error("load_checkpoint: taille de parametre differente");
        f.read(reinterpret_cast<char*>(t.data()),
               static_cast<std::streamsize>(n * sizeof(float)));
        if (!f) throw std::runtime_error("load_checkpoint: fichier tronque");
    }
}

}  // namespace at