#include "core/ops.hpp"

#include <algorithm>
#include <stdexcept>
#include <string>

namespace at {

namespace {

// Ramène un axe (éventuellement négatif) dans [0, ndim).
int64_t normalize_axis(int64_t axis, int64_t ndim, const char* op) {
    const int64_t ax = axis < 0 ? axis + ndim : axis;
    if (ax < 0 || ax >= ndim) {
        throw std::out_of_range(std::string(op) + " : axe " + std::to_string(axis) +
                                " invalide pour un tenseur a " + std::to_string(ndim) +
                                " dimension(s)");
    }
    return ax;
}

// Strides d'un shape aligné à droite sur nd dimensions.
// Une dimension de taille 1 (ou absente) reçoit un stride de 0 :
// on "reste sur place", c'est ce qui réalise le broadcasting.
std::vector<int64_t> broadcast_strides(const std::vector<int64_t>& shape, size_t nd) {
    std::vector<int64_t> st(nd, 0);
    const size_t off = nd - shape.size();
    int64_t acc = 1;
    for (size_t i = shape.size(); i-- > 0;) {
        st[off + i] = (shape[i] == 1) ? 0 : acc;
        acc *= shape[i];
    }
    return st;
}

template <typename F>
Tensor broadcast_binary(const Tensor& a, const Tensor& b, F f, const char* op) {
    if (a.empty() || b.empty()) {
        throw std::invalid_argument(std::string(op) + " : tenseur vide");
    }

    const float* pa = a.data();
    const float* pb = b.data();

    // Chemin rapide : mêmes shapes.
    if (a.same_shape(b)) {
        Tensor out(a.shape());
        float* po = out.data();
        const int64_t n = a.numel();
        for (int64_t i = 0; i < n; ++i) po[i] = f(pa[i], pb[i]);
        return out;
    }

    const std::vector<int64_t> out_shape = broadcast_shapes(a.shape(), b.shape());
    const size_t nd = out_shape.size();
    const std::vector<int64_t> sa = broadcast_strides(a.shape(), nd);
    const std::vector<int64_t> sb = broadcast_strides(b.shape(), nd);

    Tensor out(out_shape);
    float* po = out.data();
    const int64_t n = out.numel();

    // Compteur multi-dimensionnel ("odomètre") sur les indices de sortie.
    std::vector<int64_t> idx(nd, 0);
    int64_t ia = 0, ib = 0;
    for (int64_t i = 0; i < n; ++i) {
        po[i] = f(pa[ia], pb[ib]);
        for (size_t d = nd; d-- > 0;) {
            ++idx[d];
            ia += sa[d];
            ib += sb[d];
            if (idx[d] < out_shape[d]) break;
            ia -= sa[d] * out_shape[d];
            ib -= sb[d] * out_shape[d];
            idx[d] = 0;
        }
    }
    return out;
}

} // namespace

// ───────────────────────── Broadcasting ─────────────────────────

std::vector<int64_t> broadcast_shapes(const std::vector<int64_t>& a,
                                      const std::vector<int64_t>& b) {
    const size_t nd = std::max(a.size(), b.size());
    std::vector<int64_t> out(nd, 1);
    for (size_t i = 0; i < nd; ++i) {            // i = position depuis la droite
        const int64_t da = i < a.size() ? a[a.size() - 1 - i] : 1;
        const int64_t db = i < b.size() ? b[b.size() - 1 - i] : 1;
        if (da != db && da != 1 && db != 1) {
            throw std::invalid_argument("broadcast : shapes incompatibles " +
                                        shape_to_string(a) + " et " + shape_to_string(b));
        }
        out[nd - 1 - i] = (da == 1) ? db : da;
    }
    return out;
}

Tensor add(const Tensor& a, const Tensor& b) {
    return broadcast_binary(a, b, [](float x, float y) { return x + y; }, "add");
}

Tensor sub(const Tensor& a, const Tensor& b) {
    return broadcast_binary(a, b, [](float x, float y) { return x - y; }, "sub");
}

Tensor mul(const Tensor& a, const Tensor& b) {
    return broadcast_binary(a, b, [](float x, float y) { return x * y; }, "mul");
}

// ───────────────────────── matmul ─────────────────────────

Tensor matmul(const Tensor& a, const Tensor& b) {
    if (a.empty() || b.empty()) {
        throw std::invalid_argument("matmul : tenseur vide");
    }
    if (a.ndim() < 2 || b.ndim() < 2) {
        throw std::invalid_argument("matmul : il faut au moins 2 dimensions, recu " +
                                    shape_to_string(a.shape()) + " et " +
                                    shape_to_string(b.shape()));
    }

    const int64_t M = a.dim(-2);
    const int64_t K = a.dim(-1);
    const int64_t N = b.dim(-1);
    if (b.dim(-2) != K) {
        throw std::invalid_argument("matmul : dimensions internes incompatibles " +
                                    shape_to_string(a.shape()) + " x " +
                                    shape_to_string(b.shape()));
    }

    // Dimensions de batch = tout sauf les 2 dernières.
    const std::vector<int64_t> batch_a(a.shape().begin(), a.shape().end() - 2);
    const std::vector<int64_t> batch_b(b.shape().begin(), b.shape().end() - 2);
    const std::vector<int64_t> batch = broadcast_shapes(batch_a, batch_b);
    const size_t nb = batch.size();

    std::vector<int64_t> out_shape = batch;
    out_shape.push_back(M);
    out_shape.push_back(N);
    Tensor out(out_shape);                       // rempli de zéros

    // Strides de batch, comptés en "nombre de matrices".
    const std::vector<int64_t> sa = broadcast_strides(batch_a, nb);
    const std::vector<int64_t> sb = broadcast_strides(batch_b, nb);

    int64_t nbatch = 1;
    for (int64_t d : batch) nbatch *= d;

    const float* pa = a.data();
    const float* pb = b.data();
    float* po = out.data();

    std::vector<int64_t> idx(nb, 0);
    int64_t ia = 0, ib = 0;
    for (int64_t bi = 0; bi < nbatch; ++bi) {
        const float* A = pa + ia * M * K;
        const float* B = pb + ib * K * N;
        float* C = po + bi * M * N;

        // Ordre i-k-j : on parcourt B et C ligne par ligne (bon pour le cache).
        for (int64_t i = 0; i < M; ++i) {
            for (int64_t k = 0; k < K; ++k) {
                const float aik = A[i * K + k];
                const float* brow = B + k * N;
                float* crow = C + i * N;
                for (int64_t j = 0; j < N; ++j) crow[j] += aik * brow[j];
            }
        }

        for (size_t d = nb; d-- > 0;) {
            ++idx[d];
            ia += sa[d];
            ib += sb[d];
            if (idx[d] < batch[d]) break;
            ia -= sa[d] * batch[d];
            ib -= sb[d] * batch[d];
            idx[d] = 0;
        }
    }
    return out;
}

// ───────────────────────── transpose ─────────────────────────

Tensor transpose(const Tensor& a, int64_t axis0, int64_t axis1) {
    if (a.empty()) throw std::invalid_argument("transpose : tenseur vide");

    const int64_t nd_i = a.ndim();
    const size_t ax0 = static_cast<size_t>(normalize_axis(axis0, nd_i, "transpose"));
    const size_t ax1 = static_cast<size_t>(normalize_axis(axis1, nd_i, "transpose"));
    if (ax0 == ax1) return a.clone();

    const size_t nd = static_cast<size_t>(nd_i);
    const std::vector<int64_t>& in_shape = a.shape();
    std::vector<int64_t> out_shape = in_shape;
    std::swap(out_shape[ax0], out_shape[ax1]);

    Tensor out(out_shape);

    // step[d] = de combien on avance dans la SORTIE quand l'indice d
    // de l'ENTRÉE augmente de 1.
    std::vector<int64_t> step = out.strides();
    std::swap(step[ax0], step[ax1]);

    const float* pa = a.data();
    float* po = out.data();
    const int64_t n = a.numel();

    std::vector<int64_t> idx(nd, 0);
    int64_t dst = 0;
    for (int64_t i = 0; i < n; ++i) {
        po[dst] = pa[i];
        for (size_t d = nd; d-- > 0;) {
            ++idx[d];
            dst += step[d];
            if (idx[d] < in_shape[d]) break;
            dst -= step[d] * in_shape[d];
            idx[d] = 0;
        }
    }
    return out;
}

// ───────────────────────── sum / mean ─────────────────────────

Tensor sum(const Tensor& a) {
    if (a.empty()) throw std::invalid_argument("sum : tenseur vide");
    const float* pa = a.data();
    const int64_t n = a.numel();
    double acc = 0.0;                            // double : moins d'erreurs d'arrondi
    for (int64_t i = 0; i < n; ++i) acc += pa[i];
    return Tensor::full({1}, static_cast<float>(acc));
}

Tensor sum(const Tensor& a, int64_t axis, bool keepdim) {
    if (a.empty()) throw std::invalid_argument("sum : tenseur vide");

    const size_t ax = static_cast<size_t>(normalize_axis(axis, a.ndim(), "sum"));
    const std::vector<int64_t>& shape = a.shape();

    int64_t outer = 1, inner = 1;
    for (size_t d = 0; d < ax; ++d) outer *= shape[d];
    for (size_t d = ax + 1; d < shape.size(); ++d) inner *= shape[d];
    const int64_t n = shape[ax];

    std::vector<int64_t> out_shape;
    for (size_t d = 0; d < shape.size(); ++d) {
        if (d != ax) out_shape.push_back(shape[d]);
        else if (keepdim) out_shape.push_back(1);
    }
    if (out_shape.empty()) out_shape.push_back(1);   // pas de tenseur 0-D : on renvoie [1]

    Tensor out(out_shape);                       // rempli de zéros
    const float* pa = a.data();
    float* po = out.data();

    for (int64_t o = 0; o < outer; ++o) {
        for (int64_t k = 0; k < n; ++k) {
            const float* src = pa + (o * n + k) * inner;
            float* dst = po + o * inner;
            for (int64_t i = 0; i < inner; ++i) dst[i] += src[i];
        }
    }
    return out;
}

Tensor mean(const Tensor& a) {
    if (a.empty()) throw std::invalid_argument("mean : tenseur vide");
    return sum(a) * (1.0f / static_cast<float>(a.numel()));
}

Tensor mean(const Tensor& a, int64_t axis, bool keepdim) {
    if (a.empty()) throw std::invalid_argument("mean : tenseur vide");
    const int64_t ax = normalize_axis(axis, a.ndim(), "mean");
    return sum(a, ax, keepdim) * (1.0f / static_cast<float>(a.dim(ax)));
}

} // namespace at