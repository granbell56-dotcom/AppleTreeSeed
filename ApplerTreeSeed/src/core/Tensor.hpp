#pragma once
#include <cstdint>
#include <initializer_list>
#include <memory>
#include <string>
#include <vector>

namespace at {

// Tenseur dense float32, row-major, contigu.
// Le stockage est partagé (shared_ptr) : prépare reshape/vues sans copie
// et facilitera le graphe autograd.
class Tensor {
public:
    Tensor() = default;                                   // tenseur vide
    explicit Tensor(const std::vector<int64_t>& shape);   // rempli de zéros
    Tensor(const std::vector<int64_t>& shape, float value);
    Tensor(const std::vector<int64_t>& shape, const std::vector<float>& values);

    // ── Fabriques ──
    static Tensor zeros(const std::vector<int64_t>& shape);
    static Tensor ones(const std::vector<int64_t>& shape);
    static Tensor full(const std::vector<int64_t>& shape, float value);

    // ── Infos ──
    const std::vector<int64_t>& shape() const { return shape_; }
    const std::vector<int64_t>& strides() const { return strides_; }
    int64_t ndim() const { return static_cast<int64_t>(shape_.size()); }
    int64_t numel() const { return numel_; }
    int64_t dim(int64_t i) const;                         // supporte i négatif
    bool empty() const { return numel_ == 0; }

    // ── Accès aux données ──
    float*       data()       { return storage_ ? storage_->data() : nullptr; }
    const float* data() const { return storage_ ? storage_->data() : nullptr; }

    // Accès par indices multi-dimensionnels, avec vérification de bornes.
    float& operator()(std::initializer_list<int64_t> idx);
    float  operator()(std::initializer_list<int64_t> idx) const;

    // ── Copie / vue ──
    Tensor clone() const;                                  // copie profonde
    Tensor reshape(const std::vector<int64_t>& new_shape) const; // partage le stockage
    void fill(float value);

    // ── Opérations élément par élément (mêmes shapes obligatoires) ──
    Tensor operator+(const Tensor& other) const;
    Tensor operator-(const Tensor& other) const;
    Tensor operator*(const Tensor& other) const;           // produit de Hadamard
    Tensor operator*(float scalar) const;
    Tensor operator+(float scalar) const;

    // ── Affichage / comparaison ──
    std::string to_string() const;
    bool same_shape(const Tensor& other) const { return shape_ == other.shape_; }
    bool allclose(const Tensor& other, float tol = 1e-5f) const;

private:
    std::shared_ptr<std::vector<float>> storage_;
    std::vector<int64_t> shape_;
    std::vector<int64_t> strides_;
    int64_t numel_ = 0;

    void init_meta(const std::vector<int64_t>& shape);
    int64_t flat_index(std::initializer_list<int64_t> idx) const;
};

std::string shape_to_string(const std::vector<int64_t>& shape);

} // namespace at