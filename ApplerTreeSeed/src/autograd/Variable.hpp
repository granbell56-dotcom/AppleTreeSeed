#pragma once

#include <memory>
#include <vector>

#include "autograd/Node.hpp"
#include "core/Tensor.hpp"

namespace at {

// Un handle léger : copier une Variable partage le même nœud du graphe.
class Variable {
public:
    Variable() = default;
    explicit Variable(const Tensor& value, bool requires_grad = false);

    const Tensor& value() const;
    Tensor& value();
    const Tensor& grad() const; // lève une exception si aucun gradient n'a été calculé
    bool has_grad() const { return node_ && node_->has_grad; }
    bool requires_grad() const { return node_ && node_->requires_grad; }
    bool defined() const { return node_ != nullptr; }

    void zero_grad();
    void backward();
    void backward(const Tensor& grad_output);

    std::shared_ptr<Node> node() const { return node_; }
    static Variable from_node(std::shared_ptr<Node> n);

    Variable reshape(const std::vector<int64_t>& new_shape) const;

private:
    std::shared_ptr<Node> node_;
};

Variable add(const Variable& a, const Variable& b);
Variable sub(const Variable& a, const Variable& b);
Variable mul(const Variable& a, const Variable& b);
Variable matmul(const Variable& a, const Variable& b);
Variable transpose(const Variable& a, int64_t axis0, int64_t axis1);
Variable sum(const Variable& a);
Variable sum(const Variable& a, int64_t axis, bool keepdim = false);
Variable mean(const Variable& a);
Variable mean(const Variable& a, int64_t axis, bool keepdim = false);
Variable relu(const Variable& a);
Variable gelu(const Variable& a);
Variable softmax(const Variable& a);
Variable causal_mask(const Variable& scores); // masque causal additif sur les deux derniers axes
Variable add_scalar(const Variable& a, float s);
Variable scale(const Variable& a, float s);
Variable rsqrt(const Variable& a);
Variable gather_rows(const Variable& table, const std::vector<int64_t>& ids);

// Syntaxe opérateur facultative en complément des fonctions nommées.
Variable operator+(const Variable& a, const Variable& b);
Variable operator-(const Variable& a, const Variable& b);
Variable operator*(const Variable& a, const Variable& b);
Variable operator+(const Variable& a, float s);
Variable operator+(float s, const Variable& a);
Variable operator*(const Variable& a, float s);
Variable operator*(float s, const Variable& a);

} // namespace at
