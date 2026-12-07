#include <cmath>
#include <iostream>
#include <vector>

#include "autograd/Variable.hpp"
#include "core/Random.hpp"
#include "model/Model.hpp"
#include "training/AdamW.hpp"
#include "training/Loss.hpp"

using namespace at;

int main() {
    const ModelConfig config{4, 8, 16, 2, 1, 32};
    Random rng(123);
    Model model(config, rng);
    AdamW optimizer(model.parameters(), 0.012f, 0.9f, 0.999f, 1e-8f, 0.0f);

    // Suite d'entrainement cyclique : abcabcab -> cible bcabcabc.
    const std::vector<std::vector<int64_t>> input = {{0, 1, 2, 0, 1, 2, 0, 1}};
    const std::vector<int> targets = {1, 2, 0, 1, 2, 0, 1, 2};
    const float initial_loss = cross_entropy(model.forward(input), targets).value().data()[0];
    float current_loss = initial_loss;
    for (int step = 1; step <= 500; ++step) {
        optimizer.zero_grad();
        Variable loss = cross_entropy(model.forward(input), targets);
        current_loss = loss.value().data()[0];
        loss.backward();
        clip_grad_norm(model.parameters(), 1.0f);
        optimizer.step();
        if (step % 100 == 0)
            std::cout << "step " << step << " loss " << current_loss << '\n';
    }
    const float final_loss = cross_entropy(model.forward(input), targets).value().data()[0];
    std::cout << "loss initial=" << initial_loss << " final=" << final_loss << '\n';

    bool ok = true;
    if (!(final_loss < 0.1f && final_loss < initial_loss * 0.1f)) {
        std::cerr << "ECHEC: la perte finale ne satisfait pas le seuil\n";
        ok = false;
    }
    const std::vector<int64_t> generated = model.generate(input[0], 6);
    const std::vector<int64_t> expected = {0, 1, 2, 0, 1, 2, 0, 1, 2, 0, 1, 2, 0, 1};
    std::cout << "greedy:";
    for (int64_t token : generated) std::cout << ' ' << token;
    std::cout << '\n';
    if (generated != expected) {
        std::cerr << "ECHEC: generation gloutonne differente du motif attendu\n";
        ok = false;
    }
    if (optimizer.steps() != 500) ok = false;
    std::cout << (ok ? "1 OK, 0 echec(s)" : "0 OK, 1 echec(s)") << '\n';
    return ok ? 0 : 1;
}
