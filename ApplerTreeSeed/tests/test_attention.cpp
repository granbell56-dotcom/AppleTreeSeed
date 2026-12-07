#include <cmath>
#include <iostream>
#include "autograd/Variable.hpp"
#include "autograd/gradcheck.hpp"
#include "model/Attention.hpp"
using namespace at;
using Vars=std::vector<Variable>;
static int ok=0, fail=0;
static Variable linear(const Variable& x, const Variable& w, const Variable& b) {
    return add(matmul(x, w), b);
}
static Variable attention_function(const Vars& v) {
    const Variable& x = v[0];
    const int64_t batch = x.value().dim(0), seq = x.value().dim(1);
    const int64_t heads = 2, head_dim = 2;
    size_t i = 1;
    auto project = [&](const Variable& z) {
        const Variable w = v[i++], b = v[i++];
        return linear(z, w, b);
    };
    auto split = [&](const Variable& z) {
        return transpose(z.reshape({batch, seq, heads, head_dim}), 1, 2);
    };
    Variable q = split(project(x)), k = split(project(x)), value = split(project(x));
    Variable scores = scale(matmul(q, transpose(k, -1, -2)),
                            1.0f / std::sqrt(static_cast<float>(head_dim)));
    Variable probs = softmax(causal_mask(scores));
    Variable joined = transpose(matmul(probs, value), 1, 2).reshape({batch, seq, heads * head_dim});
    const Variable ow = v[i++], ob = v[i++];
    return linear(joined, ow, ob);
}
#define CHECK(c) do { if(c) ++ok; else { ++fail; std::cerr<<"FAIL line "<<__LINE__<<": " #c "\n"; } } while(0)
int main() {
    Random rng(123);
    Attention att(4,2,rng);
    Variable x(rng.normal_tensor({2,4,4},0,0.4f),true);
    Variable y=att.forward(x,true);
    CHECK(y.value().shape()==std::vector<int64_t>({2,4,4}));
    CHECK(att.parameters().size()==8);
    // Perturb future token: earlier outputs in the same sequence are unchanged.
    Tensor base=x.value().clone();
    Tensor changed=base.clone(); for(int j=0;j<4;++j) changed.data()[3*4+j]+=5.0f;
    Tensor a=att.forward(Variable(base,false),true).value();
    Tensor b=att.forward(Variable(changed,false),true).value();
    for(int t=0;t<3;++t) for(int j=0;j<4;++j) CHECK(std::fabs(a.data()[t*4+j]-b.data()[t*4+j])<1e-5f);
    // numeric gradient over input and all projection parameters
    Tensor w=rng.normal_tensor({1,3,4},0,0.7f);
    const auto params = att.parameters();
    std::vector<Tensor> inputs = {rng.normal_tensor({1,3,4},0,0.4f)};
    for (const Variable& p : params) inputs.push_back(p.value());
    CHECK(gradcheck([&](const Vars& v){
        return sum(mul(attention_function(v),Variable(w,false)));
    }, inputs,2e-3f,5e-2f,false));
    sum(att.forward(x,true)).backward();
    for (const Variable& p : params) CHECK(p.has_grad());
    std::cout<<ok<<" OK, "<<fail<<" echec(s)\n";
    return fail?1:0;
}
