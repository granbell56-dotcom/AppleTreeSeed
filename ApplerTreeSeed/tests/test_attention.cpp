#include <cmath>
#include <iostream>
#include "autograd/Variable.hpp"
#include "autograd/gradcheck.hpp"
#include "model/Attention.hpp"
using namespace at;
using Vars=std::vector<Variable>;
static int ok=0, fail=0;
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
    CHECK(gradcheck([&](const Vars& v){return sum(mul(att.forward(v[0],true),Variable(w,false)));},
                    {rng.normal_tensor({1,3,4},0,0.4f)},2e-3f,4e-2f,false));
    std::cout<<ok<<" OK, "<<fail<<" echec(s)\n";
    return fail?1:0;
}
