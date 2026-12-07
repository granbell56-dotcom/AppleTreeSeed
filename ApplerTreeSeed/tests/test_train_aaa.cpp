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

    // Trois fenetres decalees du cycle 0 1 2 : le modele voit chaque phase.
    // Cibles a plat, batch apres batch (3 x 8 = 24 valeurs).
    const std::vector<std::vector<int64_t>> input = {
        {0, 1, 2, 0, 1, 2, 0, 1},
        {1, 2, 0, 1, 2, 0, 1, 2},
        {2, 0, 1, 2, 0, 1, 2, 0}};
    const std::vector<int> targets = {
        1, 2, 0, 1, 2, 0, 1, 2,
        2, 0, 1, 2, 0, 1, 2, 0,
        0, 1, 2, 0, 1, 2, 0, 1};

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

    // Test 1 : generation courte, dans la fenetre (3 + 5 = 8 tokens).
    const std::vector<int64_t> prompt = {0, 1, 2};
    const std::vector<int64_t> generated = model.generate(prompt, 5);
    const std::vector<int64_t> expected = {0, 1, 2, 0, 1, 2, 0, 1};
    std::cout << "greedy:";
    for (int64_t token : generated) std::cout << ' ' << token;
    std::cout << '\n';
    if (generated != expected) {
        std::cerr << "ECHEC: generation gloutonne differente du motif attendu\n";
        ok = false;
    }

    // Test 2 : fenetre glissante, 3 + 20 = 23 tokens > context_len (8).
    const std::vector<int64_t> long_out = model.generate(prompt, 20);
    std::cout << "glissante:";
    for (int64_t token : long_out) std::cout << ' ' << token;
    std::cout << '\n';
    if (long_out.size() != 23) {
        std::cerr << "ECHEC: longueur attendue 23, obtenue " << long_out.size() << '\n';
        ok = false;
    }
    for (size_t i = 0; i < long_out.size(); ++i) {
        if (long_out[i] != static_cast<int64_t>(i % 3)) {
            std::cerr << "ECHEC: fenetre glissante, mauvais token a l'indice " << i << '\n';
            ok = false;
            break;
        }
    }

    // Test 3 : un prompt plus long que context_len est accepte (tronque).
    const std::vector<int64_t> long_prompt = {0, 1, 2, 0, 1, 2, 0, 1, 2, 0, 1, 2};
    const std::vector<int64_t> from_long = model.generate(long_prompt, 3);
    std::cout << "prompt long:";
    for (int64_t token : from_long) std::cout << ' ' << token;
    std::cout << '\n';
    if (from_long.size() != 15) {
        std::cerr << "ECHEC: prompt long, longueur attendue 15\n";
        ok = false;
    }
    for (size_t i = 0; i < from_long.size(); ++i) {
        if (from_long[i] != static_cast<int64_t>(i % 3)) {
            std::cerr << "ECHEC: prompt long, mauvais token a l'indice " << i << '\n';
            ok = false;
            break;
        }
    }

    if (optimizer.steps() != 500) ok = false;
    std::cout << (ok ? "1 OK, 0 echec(s)" : "0 OK, 1 echec(s)") << '\n';
    return ok ? 0 : 1;
}