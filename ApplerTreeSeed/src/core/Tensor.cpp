#include "core/Tensor.hpp"

#include <algorithm>
#include <cmath>
#include <sstream>
#include <stdexcept>

namespace at {

std::string shape_to_string(const std::vector<int64_t>& shape) {
    std::ostringstream os;
    os << "[";
    for (size_t i = 0; i < shape.size(); ++i) {
        if (i) os << ", ";
        os << shape[i];
    }
    os << "]";
    return os.str();
}

// ───────────── Construction ─────────────

void Tensor::init_meta(const std::vector<int64_t>& shape) {
    int64_t n = 1;
    for (int64_t s : shape) {
        if (s < 0) throw std::invalid_argument("Tensor: dimension negative");
        n *= s;
    }
    shape_ = shape;
    numel_ = n;
    strides_.assign(shape_.size(), 1);
    for (int64_t i = static_cast<int64_t>(shape_.size()) - 2; i >= 0; --i)
        strides_[i] = strides_[i + 1] * shape_[i + 1];
}

Tensor::Tensor(const std::vector<int64_t>& shape) {
    init_meta(shape);
    storage_ = std::make_shared<std::vector<float>>(numel_, 0.0f);
}

Tensor::Tensor(const std::vector<int64_t>& shape, float value) {
    init_meta(shape);
    storage_ = std::make_shared<std::vector<float>>(numel_, value);
}

Tensor::Tensor(const std::vector<int64_t>& shape, const std::vector<float>& values) {
    init_meta(shape);
    if (static_cast<int64_t>(values.size()) != numel_)
        throw std::invalid_argument(
            "Tensor: " + std::to_string(values.size()) + " valeurs fournies pour shape " +
            shape_to_string(shape));
    storage_ = std::make_shared<std::vector<float>>(values);
}

Tensor Tensor::zeros(const std::vector<int64_t>& shape) { return Tensor(shape, 0.0f); }
Tensor Tensor::ones(const std::vector<int64_t>& shape)  { return Tensor(shape, 1.0f); }
Tensor Tensor::full(const std::vector<int64_t>& shape, float v) { return Tensor(shape, v); }

// ───────────── Infos / accès ─────────────

int64_t Tensor::dim(int64_t i) const {
    int64_t n = ndim();
    if (i < 0) i += n;
    if (i < 0 || i >= n) throw std::out_of_range("Tensor::dim: axe invalide");
    return shape_[i];
}

int64_t Tensor::flat_index(std::initializer_list<int64_t> idx) const {
    if (static_cast<int64_t>(idx.size()) != ndim())
        throw std::out_of_range("Tensor: nombre d'indices (" + std::to_string(idx.size()) +
                                ") != ndim (" + std::to_string(ndim()) + ")");
    int64_t flat = 0, axis = 0;
    for (int64_t i : idx) {
        if (i < 0 || i >= shape_[axis])
            throw std::out_of_range("Tensor: indice " + std::to_string(i) +
                                    " hors bornes sur l'axe " + std::to_string(axis));
        flat += i * strides_[axis];
        ++axis;
    }
    return flat;
}

float& Tensor::operator()(std::initializer_list<int64_t> idx) {
    return (*storage_)[flat_index(idx)];
}
float Tensor::operator()(std::initializer_list<int64_t> idx) const {
    return (*storage_)[flat_index(idx)];
}

// ───────────── Copie / vue ─────────────

Tensor Tensor::clone() const {
    Tensor t;
    t.shape_ = shape_;
    t.strides_ = strides_;
    t.numel_ = numel_;
    if (storage_) t.storage_ = std::make_shared<std::vector<float>>(*storage_);
    return t;
}

Tensor Tensor::reshape(const std::vector<int64_t>& new_shape) const {
    // Une dimension peut valoir -1 : elle est déduite.
    std::vector<int64_t> s = new_shape;
    int64_t known = 1, unknown_axis = -1;
    for (size_t i = 0; i < s.size(); ++i) {
        if (s[i] == -1) {
            if (unknown_axis != -1) throw std::invalid_argument("reshape: un seul -1 autorise");
            unknown_axis = static_cast<int64_t>(i);
        } else {
            known *= s[i];
        }
    }
    if (unknown_axis != -1) {
        if (known == 0 || numel_ % known != 0)
            throw std::invalid_argument("reshape: impossible de deduire la dimension -1");
        s[unknown_axis] = numel_ / known;
    }
    Tensor t;
    t.init_meta(s);
    if (t.numel_ != numel_)
        throw std::invalid_argument("reshape: " + shape_to_string(shape_) + " -> " +
                                    shape_to_string(s) + " change le nombre d'elements");
    t.storage_ = storage_;   // partage du stockage, pas de copie
    return t;
}

void Tensor::fill(float value) {
    if (storage_) std::fill(storage_->begin(), storage_->end(), value);
}

// ───────────── Opérations élément par élément ─────────────

static void check_same_shape(const Tensor& a, const Tensor& b, const char* op) {
    if (!a.same_shape(b))
        throw std::invalid_argument(std::string(op) + ": shapes incompatibles " +
                                    shape_to_string(a.shape()) + " vs " +
                                    shape_to_string(b.shape()));
}

Tensor Tensor::operator+(const Tensor& o) const {
    check_same_shape(*this, o, "add");
    Tensor r(shape_);
    const float *a = data(), *b = o.data();
    float* out = r.data();
    for (int64_t i = 0; i < numel_; ++i) out[i] = a[i] + b[i];
    return r;
}

Tensor Tensor::operator-(const Tensor& o) const {
    check_same_shape(*this, o, "sub");
    Tensor r(shape_);
    const float *a = data(), *b = o.data();
    float* out = r.data();
    for (int64_t i = 0; i < numel_; ++i) out[i] = a[i] - b[i];
    return r;
}

Tensor Tensor::operator*(const Tensor& o) const {
    check_same_shape(*this, o, "mul");
    Tensor r(shape_);
    const float *a = data(), *b = o.data();
    float* out = r.data();
    for (int64_t i = 0; i < numel_; ++i) out[i] = a[i] * b[i];
    return r;
}

Tensor Tensor::operator*(float s) const {
    Tensor r(shape_);
    const float* a = data();
    float* out = r.data();
    for (int64_t i = 0; i < numel_; ++i) out[i] = a[i] * s;
    return r;
}

Tensor Tensor::operator+(float s) const {
    Tensor r(shape_);
    const float* a = data();
    float* out = r.data();
    for (int64_t i = 0; i < numel_; ++i) out[i] = a[i] + s;
    return r;
}

// ───────────── Affichage / comparaison ─────────────

bool Tensor::allclose(const Tensor& o, float tol) const {
    if (!same_shape(o)) return false;
    const float *a = data(), *b = o.data();
    for (int64_t i = 0; i < numel_; ++i)
        if (std::fabs(a[i] - b[i]) > tol) return false;
    return true;
}

std::string Tensor::to_string() const {
    std::ostringstream os;
    os << "Tensor" << shape_to_string(shape_) << " {";
    const int64_t maxshow = 16;
    const float* d = data();
    for (int64_t i = 0; i < std::min(numel_, maxshow); ++i) {
        if (i) os << ", ";
        os << d[i];
    }
    if (numel_ > maxshow) os << ", ...";
    os << "}";
    return os.str();
}

} // namespace at