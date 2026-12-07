#include <chrono>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <iostream>
#include <string>
#include <vector>

#include "core/Random.hpp"
#include "data/DataLoader.hpp"
#include "model/Model.hpp"
#include "tokenizer/Tokenizer.hpp"
#include "training/AdamW.hpp"
#include "training/Checkpoint.hpp"
#include "training/Loss.hpp"
#include "training/Scheduler.hpp"

using namespace at;

struct Options {
    std::string data_dir = "data/raw";
    std::string ckpt = "checkpoints/model.bin";
    int64_t steps = 2000;
    int64_t batch = 8;
    int64_t seq = 64;
    int64_t eval_every = 100;
    int64_t eval_batches = 5;
    int64_t warmup = 100;
    float lr = 3e-3f;
    float min_lr = 3e-4f;
    float clip = 1.0f;
    bool resume = false;
    // Modele
    ModelConfig cfg{260, 64, 64, 4, 2, 256};
};

static int64_t arg_i(const char* s) { return std::atoll(s); }

static bool parse(int argc, char** argv, Options& o) {
    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];
        auto next = [&](const char* name) -> const char* {
            if (i + 1 >= argc) {
                std::cerr << "Valeur manquante pour " << name << "\n";
                std::exit(1);
            }
            return argv[++i];
        };
        if (a == "--data") o.data_dir = next("--data");
        else if (a == "--ckpt") o.ckpt = next("--ckpt");
        else if (a == "--steps") o.steps = arg_i(next("--steps"));
        else if (a == "--batch") o.batch = arg_i(next("--batch"));
        else if (a == "--seq") o.seq = arg_i(next("--seq"));
        else if (a == "--eval-every") o.eval_every = arg_i(next("--eval-every"));
        else if (a == "--warmup") o.warmup = arg_i(next("--warmup"));
        else if (a == "--lr") o.lr = static_cast<float>(std::atof(next("--lr")));
        else if (a == "--min-lr") o.min_lr = static_cast<float>(std::atof(next("--min-lr")));
        else if (a == "--clip") o.clip = static_cast<float>(std::atof(next("--clip")));
        else if (a == "--resume") o.resume = true;
        else if (a == "--ctx") o.cfg.context_len = arg_i(next("--ctx"));
        else if (a == "--dim") o.cfg.d_model = arg_i(next("--dim"));
        else if (a == "--heads") o.cfg.n_heads = arg_i(next("--heads"));
        else if (a == "--layers") o.cfg.n_layers = arg_i(next("--layers"));
        else if (a == "--ff") o.cfg.d_ff = arg_i(next("--ff"));
        else {
            std::cerr << "Option inconnue : " << a << "\n";
            return false;
        }
    }
    if (o.seq > o.cfg.context_len) o.seq = o.cfg.context_len;
    return true;
}

static float evaluate(const Model& model, const DataLoader& dl, const Options& o, Random& rng) {
    double total = 0.0;
    for (int64_t i = 0; i < o.eval_batches; ++i) {
        Batch b = dl.sample(true, o.batch, o.seq, rng);
        Variable logits = model.forward(b.inputs);
        Variable loss = cross_entropy(logits, b.targets);
        total += static_cast<double>(loss.value().data()[0]);
    }
    return static_cast<float>(total / static_cast<double>(o.eval_batches));
}

static void sample_text(const Model& model, const Tokenizer& tok) {
    const std::vector<int64_t> prompt = tok.encode("Bonjour", true, false);
    std::vector<int64_t> out = model.generate(prompt, 80, 0.8f, 20, 1234);
    std::cout << "--- echantillon ---\n" << tok.decode(out) << "\n-------------------\n";
}

int main(int argc, char** argv) {
    Options o;
    if (!parse(argc, argv, o)) return 1;

    try {
        Tokenizer tok;
        DataLoader dl(o.data_dir, tok, 0.1f);
        std::cout << "Corpus : " << dl.num_files() << " fichier(s), "
                  << dl.total_size() << " tokens (train " << dl.train_size()
                  << ", val " << dl.val_size() << ")\n";

        Random rng(42);
        Model model(o.cfg, rng);

        int64_t n_params = 0;
        for (const Variable& v : model.parameters()) n_params += v.value().numel();
        std::cout << "Modele : " << n_params << " parametres (ctx=" << o.cfg.context_len
                  << ", dim=" << o.cfg.d_model << ", couches=" << o.cfg.n_layers
                  << ", tetes=" << o.cfg.n_heads << ")\n";

        if (o.resume) {
            load_checkpoint(model, o.ckpt);
            std::cout << "Reprise depuis " << o.ckpt << "\n";
        }

        AdamW opt(model.parameters(), o.lr);
        Scheduler sched(o.lr, o.min_lr, o.warmup, o.steps);
        Random data_rng(7), eval_rng(99);

        const auto t0 = std::chrono::steady_clock::now();
        double run_loss = 0.0;
        int64_t run_n = 0;

        for (int64_t step = 0; step < o.steps; ++step) {
            opt.set_lr(sched.lr_at(step));
            opt.zero_grad();

            Batch b = dl.sample(false, o.batch, o.seq, data_rng);
            Variable logits = model.forward(b.inputs);
            Variable loss = cross_entropy(logits, b.targets);
            loss.backward();
            const float gnorm = clip_grad_norm(model.parameters(), o.clip);
            opt.step();

            run_loss += static_cast<double>(loss.value().data()[0]);
            ++run_n;

            if ((step + 1) % o.eval_every == 0 || step + 1 == o.steps) {
                const float val = evaluate(model, dl, o, eval_rng);
                const double secs = std::chrono::duration<double>(
                    std::chrono::steady_clock::now() - t0).count();
                std::cout << "etape " << (step + 1) << "/" << o.steps
                          << " | train " << (run_loss / static_cast<double>(run_n))
                          << " | val " << val
                          << " | lr " << opt.lr()
                          << " | |g| " << gnorm
                          << " | " << secs << " s\n";
                run_loss = 0.0;
                run_n = 0;
                save_checkpoint(model, o.ckpt);
                sample_text(model, tok);
            }
        }
        std::cout << "Termine. Checkpoint : " << o.ckpt << "\n";
    } catch (const std::exception& e) {
        std::cerr << "Erreur : " << e.what() << "\n";
        return 1;
    }
    return 0;
}