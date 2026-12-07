#include "autograd/Variable.hpp"
#include "core/activations.hpp"

#include <algorithm>
#include <stdexcept>
#include <unordered_set>

#include "core/ops.hpp"

namespace at {

namespace {

// Ramène un gradient de shape "diffusée" vers la shape d'origine `target`.
// Inverse du broadcasting : on somme les axes qui ont été répétés.
Tensor sum_to_shape(const Tensor& g, const std::vector<int64_t>& target) {
    if (g.shape() == target) return g;

    Tensor r = g;
    // 1) Axes ajoutés à gauche (target a moins de dimensions) : on les somme.
    while (r.ndim() > static_cast<int64_t>(target.size())) {
        r = sum(r, 0, false);
        // sum sans axe restant renvoie [1] ; on s'arrête si on est à 1 dim
        if (r.ndim() == 1 && target.empty()) break;
    }
    // 2) Axes de taille 1 dans target mais >1 dans r : somme avec keepdim.
    for (int64_t d = 0; d < static_cast<int64_t>(target.size()); ++d) {
        if (target[d] == 1 && r.dim(d) != 1) r = sum(r, d, true);
    }
    if (r.shape() != target) r = r.reshape(target);
    return r;
}

// Crée un nœud résultat : requires_grad si au moins un parent en a besoin.
Variable make_result(const Tensor& value,
                     const std::vector<Variable>& parents) {
    bool rg = false;
    for (const auto& p : parents) rg = rg || p.requires_grad();
    Variable out(value, rg);
    if (rg) {
        for (const auto& p : parents) out.node()->parents.push_back(p.node());
    }
    return out;
}

} // namespace

// ───────────── Variable ─────────────

Variable::Variable(const Tensor& value, bool requires_grad)
    : node_(std::make_shared<Node>()) {
    node_->value = value;
    node_->requires_grad = requires_grad;
}

const Tensor& Variable::value() const {
    if (!node_) throw std::runtime_error("Variable::value : variable non definie");
    return node_->value;
}

Tensor& Variable::value() {
    if (!node_) throw std::runtime_error("Variable::value : variable non definie");
    return node_->value;
}

Variable Variable::from_node(std::shared_ptr<Node> n) {
    Variable v;
    v.node_ = std::move(n);
    return v;
}

const Tensor& Variable::grad() const {
    if (!has_grad()) throw std::runtime_error("Variable::grad : pas de gradient calcule");
    return node_->grad;
}

void Variable::zero_grad() {
    if (node_) {
        node_->has_grad = false;
        node_->grad = Tensor();
    }
}

void Variable::backward() {
    if (!node_) throw std::runtime_error("backward : variable non definie");
    if (node_->value.numel() != 1)
        throw std::invalid_argument(
            "backward() sans argument : la variable doit avoir 1 element, shape = " +
            shape_to_string(node_->value.shape()));
    backward(Tensor::ones(node_->value.shape()));
}

void Variable::backward(const Tensor& grad_output) {
    if (!node_) throw std::runtime_error("backward : variable non definie");
    if (!node_->requires_grad)
        throw std::runtime_error("backward : cette variable ne necessite pas de gradient");
    if (grad_output.shape() != node_->value.shape())
        throw std::invalid_argument("backward : shape du gradient " +
                                    shape_to_string(grad_output.shape()) + " != shape de la valeur " +
                                    shape_to_string(node_->value.shape()));

    // Tri topologique (DFS itératif : pas de débordement de pile sur un grand graphe).
    std::vector<Node*> order;
    std::unordered_set<Node*> visited;
    struct Frame { Node* n; size_t next; };
    std::vector<Frame> stack;
    stack.push_back({node_.get(), 0});
    visited.insert(node_.get());
    while (!stack.empty()) {
        Frame& f = stack.back();
        if (f.next < f.n->parents.size()) {
            Node* p = f.n->parents[f.next++].get();
            if (p->requires_grad && !visited.count(p)) {
                visited.insert(p);
                stack.push_back({p, 0});
            }
        } else {
            order.push_back(f.n);     // post-ordre : parents avant enfants
            stack.pop_back();
        }
    }

    node_->accumulate_grad(grad_output);

    // Sens inverse : de la sortie vers les entrées.
    for (auto it = order.rbegin(); it != order.rend(); ++it) {
        Node* n = *it;
        if (n->backward_fn && n->has_grad) n->backward_fn(n->grad);
    }
}

// ───────────── Opérations ─────────────

Variable add(const Variable& a, const Variable& b) {
    Variable out = make_result(add(a.value(), b.value()), {a, b});
    if (out.requires_grad()) {
        auto na = a.node(), nb = b.node();
        auto sa = a.value().shape(), sb = b.value().shape();
        out.node()->backward_fn = [na, nb, sa, sb](const Tensor& g) {
            if (na->requires_grad) na->accumulate_grad(sum_to_shape(g, sa));
            if (nb->requires_grad) nb->accumulate_grad(sum_to_shape(g, sb));
        };
    }
    return out;
}

Variable sub(const Variable& a, const Variable& b) {
    Variable out = make_result(sub(a.value(), b.value()), {a, b});
    if (out.requires_grad()) {
        auto na = a.node(), nb = b.node();
        auto sa = a.value().shape(), sb = b.value().shape();
        out.node()->backward_fn = [na, nb, sa, sb](const Tensor& g) {
            if (na->requires_grad) na->accumulate_grad(sum_to_shape(g, sa));
            if (nb->requires_grad) nb->accumulate_grad(sum_to_shape(g, sb) * -1.0f);
        };
    }
    return out;
}

Variable mul(const Variable& a, const Variable& b) {
    Variable out = make_result(mul(a.value(), b.value()), {a, b});
    if (out.requires_grad()) {
        auto na = a.node(), nb = b.node();
        // d(a*b)/da = b ; d(a*b)/db = a   (valeurs capturées par copie : stockage partagé, peu coûteux)
        Tensor va = a.value(), vb = b.value();
        auto sa = va.shape(), sb = vb.shape();
        out.node()->backward_fn = [na, nb, va, vb, sa, sb](const Tensor& g) {
            if (na->requires_grad) na->accumulate_grad(sum_to_shape(mul(g, vb), sa));
            if (nb->requires_grad) nb->accumulate_grad(sum_to_shape(mul(g, va), sb));
        };
    }
    return out;
}

// ───────────── matmul ─────────────
// C = A·B  =>  dA = G·Bᵀ ,  dB = Aᵀ·G
// Si les dimensions de batch ont été diffusées, sum_to_shape les re-somme
// (ex. [B,T,D] x [D,E] : dB est calculé en [B,D,E] puis sommé en [D,E]).
Variable matmul(const Variable& a, const Variable& b) {
    Variable out = make_result(matmul(a.value(), b.value()), {a, b});
    if (out.requires_grad()) {
        auto na = a.node(), nb = b.node();
        Tensor va = a.value(), vb = b.value();
        auto sa = va.shape(), sb = vb.shape();
        out.node()->backward_fn = [na, nb, va, vb, sa, sb](const Tensor& g) {
            if (na->requires_grad) {
                Tensor ga = matmul(g, transpose(vb, -1, -2));
                na->accumulate_grad(sum_to_shape(ga, sa));
            }
            if (nb->requires_grad) {
                Tensor gb = matmul(transpose(va, -1, -2), g);
                nb->accumulate_grad(sum_to_shape(gb, sb));
            }
        };
    }
    return out;
}

// ───────────── transpose ─────────────
// La transposée est son propre inverse : on retranspose le gradient.
Variable transpose(const Variable& a, int64_t axis0, int64_t axis1) {
    Variable out = make_result(transpose(a.value(), axis0, axis1), {a});
    if (out.requires_grad()) {
        auto na = a.node();
        out.node()->backward_fn = [na, axis0, axis1](const Tensor& g) {
            na->accumulate_grad(transpose(g, axis0, axis1));
        };
    }
    return out;
}

// ───────────── sum ─────────────
// Le gradient est "re-diffusé" sur toute la shape d'entrée.
Variable sum(const Variable& a) {
    Variable out = make_result(sum(a.value()), {a});
    if (out.requires_grad()) {
        auto na = a.node();
        auto sa = a.value().shape();
        out.node()->backward_fn = [na, sa](const Tensor& g) {
            na->accumulate_grad(Tensor::full(sa, g.data()[0]));
        };
    }
    return out;
}

Variable sum(const Variable& a, int64_t axis, bool keepdim) {
    Variable out = make_result(sum(a.value(), axis, keepdim), {a});
    if (out.requires_grad()) {
        auto na = a.node();
        auto sa = a.value().shape();
        const int64_t ax = axis < 0 ? axis + static_cast<int64_t>(sa.size()) : axis;
        out.node()->backward_fn = [na, sa, ax](const Tensor& g) {
            // On remet l'axe réduit avec une taille 1, puis on diffuse.
            std::vector<int64_t> kshape = sa;
            kshape[ax] = 1;
            Tensor gk = g.reshape(kshape);
            na->accumulate_grad(add(Tensor::zeros(sa), gk));   // broadcast
        };
    }
    return out;
}

// ───────────── mean ─────────────
// Comme sum, mais divisé par le nombre d'éléments réduits.
Variable mean(const Variable& a) {
    Variable out = make_result(mean(a.value()), {a});
    if (out.requires_grad()) {
        auto na = a.node();
        auto sa = a.value().shape();
        const float inv = 1.0f / static_cast<float>(a.value().numel());
        out.node()->backward_fn = [na, sa, inv](const Tensor& g) {
            na->accumulate_grad(Tensor::full(sa, g.data()[0] * inv));
        };
    }
    return out;
}

Variable mean(const Variable& a, int64_t axis, bool keepdim) {
    Variable out = make_result(mean(a.value(), axis, keepdim), {a});
    if (out.requires_grad()) {
        auto na = a.node();
        auto sa = a.value().shape();
        const int64_t ax = axis < 0 ? axis + static_cast<int64_t>(sa.size()) : axis;
        const float inv = 1.0f / static_cast<float>(sa[ax]);
        out.node()->backward_fn = [na, sa, ax, inv](const Tensor& g) {
            std::vector<int64_t> kshape = sa;
            kshape[ax] = 1;
            Tensor gk = g.reshape(kshape) * inv;
            na->accumulate_grad(add(Tensor::zeros(sa), gk));   // broadcast
        };
    }
    return out;
}

// ───────────── relu ─────────────
// d/dx = 1 si x > 0, sinon 0
Variable relu(const Variable& a) {
    Variable out = make_result(relu(a.value()), {a});
    if (out.requires_grad()) {
        auto na = a.node();
        Tensor x = a.value();
        out.node()->backward_fn = [na, x](const Tensor& g) {
            Tensor r(x.shape());
            const float* px = x.data();
            const float* pg = g.data();
            float* pr = r.data();
            for (int64_t i = 0; i < x.numel(); ++i)
                pr[i] = px[i] > 0.0f ? pg[i] : 0.0f;
            na->accumulate_grad(r);
        };
    }
    return out;
}

// ───────────── gelu (approximation tanh) ─────────────
// gelu(x) = 0.5 x (1 + tanh(u)),  u = k (x + c x^3)
// d/dx = 0.5 (1 + t) + 0.5 x (1 - t^2) k (1 + 3 c x^2),  t = tanh(u)
Variable gelu(const Variable& a) {
    Variable out = make_result(gelu(a.value()), {a});
    if (out.requires_grad()) {
        auto na = a.node();
        Tensor x = a.value();
        out.node()->backward_fn = [na, x](const Tensor& g) {
            const float k = 0.7978845608028654f;
            const float c = 0.044715f;
            Tensor r(x.shape());
            const float* px = x.data();
            const float* pg = g.data();
            float* pr = r.data();
            for (int64_t i = 0; i < x.numel(); ++i) {
                float v = px[i];
                float t = std::tanh(k * (v + c * v * v * v));
                float d = 0.5f * (1.0f + t) +
                          0.5f * v * (1.0f - t * t) * k * (1.0f + 3.0f * c * v * v);
                pr[i] = pg[i] * d;
            }
            na->accumulate_grad(r);
        };
    }
    return out;
}

// ───────────── softmax (dernière dimension) ─────────────
// Pour chaque ligne : dx_i = y_i * (g_i - sum_j g_j y_j)
Variable softmax(const Variable& a) {
    Tensor y = softmax(a.value());
    Variable out = make_result(y, {a});
    if (out.requires_grad()) {
        auto na = a.node();
        out.node()->backward_fn = [na, y](const Tensor& g) {
            const int64_t n = y.dim(-1);
            const int64_t rows = y.numel() / n;
            Tensor r(y.shape());
            const float* py = y.data();
            const float* pg = g.data();
            float* pr = r.data();
            for (int64_t i = 0; i < rows; ++i) {
                const float* yr = py + i * n;
                const float* gr = pg + i * n;
                float* rr = pr + i * n;
                float dot = 0.0f;
                for (int64_t j = 0; j < n; ++j) dot += gr[j] * yr[j];
                for (int64_t j = 0; j < n; ++j) rr[j] = yr[j] * (gr[j] - dot);
            }
            na->accumulate_grad(r);
        };
    }
    return out;
}

// Ajoute -inf aux positions futures, sur les deux derniers axes [..., query, key].
// Construit via add pour conserver le chemin de gradient vers les scores.
Variable causal_mask(const Variable& scores) {
    const auto& sh = scores.value().shape();
    if (sh.size() < 2 || sh[sh.size()-2] != sh[sh.size()-1])
        throw std::invalid_argument("causal_mask: attend [ ..., sequence, sequence ]");
    const int64_t n = sh.back();
    Tensor mask(sh, 0.0f);
    const int64_t matrices = scores.value().numel() / (n*n);
    for (int64_t m=0; m<matrices; ++m)
        for (int64_t i=0; i<n; ++i)
            for (int64_t j=i+1; j<n; ++j) mask.data()[m*n*n+i*n+j] = -1.0e9f;
    return add(scores, Variable(mask, false));
}

Variable add_scalar(const Variable& a, float s) {
    Variable out = make_result(a.value() + s, {a});
    if (out.requires_grad()) {
        auto na = a.node();
        out.node()->backward_fn = [na](const Tensor& g) { na->accumulate_grad(g); };
    }
    return out;
}

Variable scale(const Variable& a, float s) {
    Variable out = make_result(a.value() * s, {a});
    if (out.requires_grad()) {
        auto na = a.node();
        out.node()->backward_fn = [na, s](const Tensor& g) { na->accumulate_grad(g * s); };
    }
    return out;
}

// y = x^(-1/2)  =>  dy/dx = -0.5 * y^3
Variable rsqrt(const Variable& a) {
    Tensor y(a.value().shape());
    const float* px = a.value().data();
    float* py = y.data();
    for (int64_t i = 0; i < y.numel(); ++i) py[i] = 1.0f / std::sqrt(px[i]);
    Variable out = make_result(y, {a});
    if (out.requires_grad()) {
        auto na = a.node();
        out.node()->backward_fn = [na, y](const Tensor& g) {
            Tensor r(y.shape());
            const float* pg = g.data();
            const float* py = y.data();
            float* pr = r.data();
            for (int64_t i = 0; i < y.numel(); ++i)
                pr[i] = pg[i] * (-0.5f) * py[i] * py[i] * py[i];
            na->accumulate_grad(r);
        };
    }
    return out;
}

Variable Variable::reshape(const std::vector<int64_t>& new_shape) const {
    if (!node_) throw std::runtime_error("reshape : variable non definie");
    Tensor y = node_->value.reshape(new_shape);
    Variable out = make_result(y, {*this});
    if (out.requires_grad()) {
        auto parent = node_;
        const auto old_shape = node_->value.shape();
        out.node()->backward_fn = [parent, old_shape](const Tensor& g) {
            parent->accumulate_grad(g.reshape(old_shape));
        };
    }
    return out;
}

// out[i] = table[ids[i]]. Le gradient se re-accumule dans les lignes utilisées
// (un même token répété reçoit la somme de ses gradients).
Variable gather_rows(const Variable& table, const std::vector<int64_t>& ids) {
    const Tensor& T = table.value();
    if (T.ndim() != 2) throw std::invalid_argument("gather_rows : table [V,D] attendue");
    const int64_t V = T.dim(0), D = T.dim(1);
    const int64_t N = static_cast<int64_t>(ids.size());

    Tensor y({N, D});
    for (int64_t i = 0; i < N; ++i) {
        if (ids[i] < 0 || ids[i] >= V)
            throw std::out_of_range("gather_rows : id " + std::to_string(ids[i]) +
                                    " hors vocabulaire (taille " + std::to_string(V) + ")");
        std::copy(T.data() + ids[i] * D, T.data() + (ids[i] + 1) * D, y.data() + i * D);
    }

    Variable out = make_result(y, {table});
    if (out.requires_grad()) {
        auto nt = table.node();
        out.node()->backward_fn = [nt, ids, V, D](const Tensor& g) {
            Tensor r({V, D});                              // zéros
            const int64_t N = static_cast<int64_t>(ids.size());
            for (int64_t i = 0; i < N; ++i) {
                float* dst = r.data() + ids[i] * D;
                const float* src = g.data() + i * D;
                for (int64_t j = 0; j < D; ++j) dst[j] += src[j];
            }
            nt->accumulate_grad(r);
        };
    }
    return out;
}
Variable operator+(const Variable& a, const Variable& b) { return add(a, b); }
Variable operator-(const Variable& a, const Variable& b) { return sub(a, b); }
Variable operator*(const Variable& a, const Variable& b) { return mul(a, b); }
Variable operator+(const Variable& a, float s) { return add_scalar(a, s); }
Variable operator+(float s, const Variable& a) { return add_scalar(a, s); }
Variable operator*(const Variable& a, float s) { return scale(a, s); }
Variable operator*(float s, const Variable& a) { return scale(a, s); }

} // namespace at
