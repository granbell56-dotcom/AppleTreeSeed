#pragma once
#include <cstdint>
#include <vector>

#include "core/Tensor.hpp"

namespace at {

// ── Broadcasting ──
// Règle (comme NumPy/PyTorch) : on aligne les shapes à droite ;
// deux dimensions sont compatibles si elles sont égales ou si l'une vaut 1.
// Exemple : [B,T,D] + [D] -> [B,T,D]     [2,1] + [1,3] -> [2,3]
std::vector<int64_t> broadcast_shapes(const std::vector<int64_t>& a,
                                      const std::vector<int64_t>& b);

// Opérations élément par élément AVEC broadcasting.
// (Les opérateurs + - * de Tensor restent stricts : mêmes shapes.)
Tensor add(const Tensor& a, const Tensor& b);
Tensor sub(const Tensor& a, const Tensor& b);
Tensor mul(const Tensor& a, const Tensor& b);

// ── Produit matriciel ──
// a : [..., M, K]   b : [..., K, N]   ->   [..., M, N]
// Les dimensions de batch (...) sont broadcastées :
//   [M,K]   x [K,N]   -> [M,N]
//   [B,T,D] x [D,E]   -> [B,T,E]     (couche Linear)
//   [B,M,K] x [B,K,N] -> [B,M,N]     (attention)
Tensor matmul(const Tensor& a, const Tensor& b);

// ── Transposition ──
// Échange deux axes (indices négatifs acceptés). Renvoie une COPIE.
Tensor transpose(const Tensor& a, int64_t axis0, int64_t axis1);

// ── Réductions ──
// Sans axe : réduit tout le tenseur, résultat de shape [1].
// Avec axe : réduit cet axe. keepdim=true garde l'axe avec une taille 1.
Tensor sum(const Tensor& a);
Tensor sum(const Tensor& a, int64_t axis, bool keepdim = false);
Tensor mean(const Tensor& a);
Tensor mean(const Tensor& a, int64_t axis, bool keepdim = false);

} // namespace at