#pragma once
#include <cstdint>
#include <string>

#include "model/Model.hpp"

namespace at {

// Format binaire : magic "ATSD", version, ModelConfig (6 x int64), nb de params,
// puis pour chaque parametre : numel (int64) + floats bruts.
void save_checkpoint(const Model& model, const std::string& path);

// Charge dans un modele deja construit avec la meme configuration.
// Leve std::runtime_error si la config ou les tailles different.
void load_checkpoint(Model& model, const std::string& path);

}  // namespace at