// AppleTreeSeed - entrainement et discussion avec le modele.
//
// Modes :
//   (rien)        entraine une fois (--steps etapes), garde le MEILLEUR modele
//   --loop        entraine en boucle, tout seul, jusqu'a Ctrl+C (ou --patience)
//   --chat        discute avec le modele sauvegarde (checkpoint)
//   --generate T  genere une suite au texte T puis quitte
#include <chrono>
#include <csignal>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iostream>
#include <limits>
#include <stdexcept>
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
    int64_t steps = 2000;        // etapes par tour d'entrainement
    int64_t batch = 8;
    int64_t seq = 64;
    int64_t eval_every = 100;
    int64_t eval_batches = 5;
    int64_t warmup = 100;
    int64_t patience = 0;        // 0 = ne jamais s'arreter ; sinon nb d'evaluations sans progres
    float lr = 3e-3f;
    float min_lr = 3e-4f;
    float clip = 1.0f;
    bool resume = false;
    bool loop = false;
    bool chat = false;
    bool has_generate = false;
    std::string generate_prompt;
    // Generation
    float temperature = 0.8f;
    int64_t top_k = 20;
    int64_t max_new = 200;
    // Modele
    ModelConfig cfg{260, 64, 64, 4, 2, 256};
};

static volatile std::sig_atomic_t g_stop = 0;
static void on_sigint(int) { g_stop = 1; }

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
        else if (a == "--patience") o.patience = arg_i(next("--patience"));
        else if (a == "--lr") o.lr = static_cast<float>(std::atof(next("--lr")));
        else if (a == "--min-lr") o.min_lr = static_cast<float>(std::atof(next("--min-lr")));
        else if (a == "--clip") o.clip = static_cast<float>(std::atof(next("--clip")));
        else if (a == "--resume") o.resume = true;
        else if (a == "--loop") o.loop = true;
        else if (a == "--chat") o.chat = true;
        else if (a == "--generate") { o.has_generate = true; o.generate_prompt = next("--generate"); }
        else if (a == "--temp") o.temperature = static_cast<float>(std::atof(next("--temp")));
        else if (a == "--topk") o.top_k = arg_i(next("--topk"));
        else if (a == "--max-new") o.max_new = arg_i(next("--max-new"));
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

// Lit la configuration du modele dans l'en-tete d'un checkpoint
// (format : "ATSD", int32 version, puis 6 x int64 -- voir Checkpoint.cpp).
static bool read_config(const std::string& path, ModelConfig& out) {
    std::ifstream f(path, std::ios::binary);
    if (!f) return false;
    char magic[4];
    int32_t version = 0;
    f.read(magic, 4);
    f.read(reinterpret_cast<char*>(&version), sizeof(version));
    if (!f || std::memcmp(magic, "ATSD", 4) != 0) return false;
    int64_t c[6];
    f.read(reinterpret_cast<char*>(c), sizeof(c));
    if (!f) return false;
    out = ModelConfig{c[0], c[1], c[2], c[3], c[4], c[5]};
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

// ------------------------------------------------------------------ entrainement
static int run_train(Options& o) {
    Tokenizer tok;

    // En reprise, la configuration vient du checkpoint : plus besoin de repeter --dim, --layers...
    if (o.resume) {
        ModelConfig c{};
        if (read_config(o.ckpt, c)) {
            o.cfg = c;
            if (o.seq > o.cfg.context_len) o.seq = o.cfg.context_len;
        }
    }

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
    Random data_rng(7), eval_rng(99);

    std::signal(SIGINT, on_sigint);
    if (o.loop) std::cout << "Mode boucle : Ctrl+C pour arreter (le meilleur modele est deja sauvegarde).\n";

    const auto t0 = std::chrono::steady_clock::now();
    float best_val = std::numeric_limits<float>::infinity();
    int64_t last_total = -1;
    int64_t bad_evals = 0;
    int64_t round = 0;
    bool stop = false;

    do {
        ++round;

        // Le dossier de textes est relu a chaque tour : on peut y ajouter des fichiers
        // pendant que le modele s'entraine.
        DataLoader dl(o.data_dir, tok, 0.1f);
        if (dl.val_size() < o.seq + 1) {
            throw std::runtime_error(
                "corpus trop petit (" + std::to_string(dl.total_size()) + " tokens, validation "
                + std::to_string(dl.val_size()) + ") pour seq=" + std::to_string(o.seq)
                + " : ajoutez du texte .txt dans " + o.data_dir
                + " (environ " + std::to_string((o.seq + 1) * 10) + " caracteres minimum) ou reduisez --seq");
        }
        std::cout << "Tour " << round << " | corpus : " << dl.num_files() << " fichier(s), "
                  << dl.total_size() << " tokens (train " << dl.train_size()
                  << ", val " << dl.val_size() << ")\n";

        // Nouveau corpus => la validation n'est plus comparable : on repart de zero.
        if (dl.total_size() != last_total) {
            best_val = evaluate(model, dl, o, eval_rng);
            bad_evals = 0;
            last_total = dl.total_size();
        }

        Scheduler sched(o.lr, o.min_lr, o.warmup, o.steps);
        double run_loss = 0.0;
        int64_t run_n = 0;

        for (int64_t step = 0; step < o.steps && !g_stop; ++step) {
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
                const bool better = val < best_val;
                std::cout << "tour " << round << " etape " << (step + 1) << "/" << o.steps
                          << " | train " << (run_loss / static_cast<double>(run_n))
                          << " | val " << val << (better ? " *" : "")
                          << " | lr " << opt.lr()
                          << " | |g| " << gnorm
                          << " | " << secs << " s\n";
                run_loss = 0.0;
                run_n = 0;
                if (better) {
                    best_val = val;
                    bad_evals = 0;
                    save_checkpoint(model, o.ckpt);  // on ne garde que le meilleur
                    sample_text(model, tok);
                } else {
                    ++bad_evals;
                    if (o.patience > 0 && bad_evals >= o.patience) {
                        std::cout << "Aucun progres depuis " << bad_evals
                                  << " evaluations : arret.\n";
                        stop = true;
                        break;
                    }
                }
            }
        }
    } while (o.loop && !g_stop && !stop);

    if (g_stop) std::cout << "Interrompu (Ctrl+C).\n";
    std::cout << "Termine. Meilleure validation : " << best_val
              << " | checkpoint : " << o.ckpt << "\n";
    return 0;
}

// ------------------------------------------------------------------ generation / chat
static std::string reply(const Model& model, const Tokenizer& tok, const Options& o,
                         const std::string& text, uint64_t seed) {
    const std::vector<int64_t> prompt = tok.encode(text, true, false);
    const std::vector<int64_t> out =
        model.generate(prompt, o.max_new, o.temperature, o.top_k, seed);
    const std::vector<int64_t> fresh(out.begin() + static_cast<std::ptrdiff_t>(prompt.size()),
                                     out.end());
    return tok.decode(fresh);
}

static bool load_for_inference(const Options& o, Random& rng, std::vector<Model>& holder) {
    ModelConfig c{};
    if (!read_config(o.ckpt, c)) {
        std::cerr << "Aucun modele trouve dans " << o.ckpt
                  << ". Lancez d'abord un entrainement (main.exe ou main.exe --loop).\n";
        return false;
    }
    holder.emplace_back(c, rng);
    load_checkpoint(holder.back(), o.ckpt);
    return true;
}

static int run_generate(const Options& o) {
    Random rng(42);
    std::vector<Model> holder;
    if (!load_for_inference(o, rng, holder)) return 1;
    Tokenizer tok;
    std::cout << o.generate_prompt << reply(holder.back(), tok, o, o.generate_prompt, 1234) << "\n";
    return 0;
}

static int run_chat(const Options& o) {
    Random rng(42);
    std::vector<Model> holder;
    if (!load_for_inference(o, rng, holder)) return 1;
    const Model& model = holder.back();
    Tokenizer tok;

    std::cout << "AppleTreeSeed - discussion (modele : ctx=" << model.config().context_len
              << ", dim=" << model.config().d_model << ")\n"
              << "Ce modele continue le texte que vous ecrivez ; il ne comprend pas les questions.\n"
              << "Commandes : /quit pour sortir.\n\n";

    uint64_t seed = static_cast<uint64_t>(
        std::chrono::steady_clock::now().time_since_epoch().count());
    std::string line;
    while (true) {
        std::cout << "Vous > " << std::flush;
        if (!std::getline(std::cin, line)) break;
        while (!line.empty() && (line.back() == '\r' || line.back() == ' ')) line.pop_back();
        if (line.empty()) continue;
        if (line == "/quit" || line == "/exit") break;
        std::cout << "IA   > " << reply(model, tok, o, line, seed++) << "\n\n";
    }
    return 0;
}

int main(int argc, char** argv) {
    Options o;
    if (!parse(argc, argv, o)) return 1;

    try {
        if (o.chat) return run_chat(o);
        if (o.has_generate) return run_generate(o);
        return run_train(o);
    } catch (const std::exception& e) {
        std::cerr << "Erreur : " << e.what() << "\n";
        return 1;
    }
}