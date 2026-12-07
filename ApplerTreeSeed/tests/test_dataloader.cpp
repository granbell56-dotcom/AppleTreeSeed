#include <cstdio>
#include <filesystem>
#include <fstream>
#include <vector>

#include "core/Random.hpp"
#include "data/DataLoader.hpp"
#include "model/Model.hpp"
#include "test_utils.hpp"
#include "tokenizer/Tokenizer.hpp"
#include "training/Checkpoint.hpp"

using namespace at;
namespace fs = std::filesystem;

static void test_split_et_tailles() {
    std::vector<int64_t> toks(100);
    for (int i = 0; i < 100; ++i) toks[i] = i;
    DataLoader dl(toks, 0.2f);
    CHECK(dl.total_size() == 100);
    CHECK(dl.val_size() == 20);
    CHECK(dl.train_size() == 80);
}

static void test_cibles_decalees() {
    std::vector<int64_t> toks(200);
    for (int i = 0; i < 200; ++i) toks[i] = i;  // flux = indices : cible = entree + 1
    DataLoader dl(toks, 0.1f);
    Random rng(7);
    Batch b = dl.sample(false, 4, 16, rng);
    CHECK(b.inputs.size() == 4);
    CHECK(b.targets.size() == 64);
    bool ok = true;
    for (size_t i = 0; i < 4; ++i) {
        CHECK(b.inputs[i].size() == 16);
        for (size_t t = 0; t < 16; ++t)
            if (b.targets[i * 16 + t] != static_cast<int>(b.inputs[i][t] + 1)) ok = false;
    }
    CHECK(ok);
}

static void test_train_val_disjoints() {
    std::vector<int64_t> toks(300);
    for (int i = 0; i < 300; ++i) toks[i] = i;
    DataLoader dl(toks, 0.2f);  // train: 0..239 ; val: 240..299
    Random rng(3);
    bool ok = true;
    for (int k = 0; k < 50; ++k) {
        Batch tr = dl.sample(false, 2, 8, rng);
        for (auto& s : tr.inputs) for (auto id : s) if (id >= 240) ok = false;
        for (int tgt : tr.targets) if (tgt >= 240) ok = false;
        Batch va = dl.sample(true, 2, 8, rng);
        for (auto& s : va.inputs) for (auto id : s) if (id < 240) ok = false;
    }
    CHECK(ok);
}

static void test_erreurs() {
    std::vector<int64_t> toks(10, 1);
    DataLoader dl(toks, 0.0f);
    Random rng(1);
    CHECK_THROWS(dl.sample(false, 1, 10, rng));   // il faut seq_len+1 tokens
    CHECK_THROWS(dl.sample(false, 0, 4, rng));
    CHECK_THROWS(dl.sample(true, 1, 4, rng));     // validation vide
    CHECK_THROWS(DataLoader(toks, 1.0f));
    Tokenizer tok;
    CHECK_THROWS(DataLoader("dossier_inexistant_xyz", tok, 0.1f));
}

static void test_lecture_dossier() {
    const fs::path dir = fs::temp_directory_path() / "at_test_dataloader";
    fs::remove_all(dir);
    fs::create_directories(dir);
    { std::ofstream f(dir / "a.txt", std::ios::binary); f << "abc"; }
    { std::ofstream f(dir / "b.txt", std::ios::binary); f << "de"; }
    { std::ofstream f(dir / "ignore.md"); f << "xxx"; }

    Tokenizer tok;
    DataLoader dl(dir.string(), tok, 0.0f);
    CHECK(dl.num_files() == 2);
    CHECK(dl.total_size() == (3 + 2) + 2 * 2);  // octets + BOS/EOS par fichier
    fs::remove_all(dir);
}

static void test_checkpoint_aller_retour() {
    const ModelConfig cfg{8, 8, 16, 2, 1, 32};
    Random r1(1), r2(2);
    Model a(cfg, r1);
    Model b(cfg, r2);  // poids differents
    const fs::path p = fs::temp_directory_path() / "at_test_ckpt" / "m.bin";

    save_checkpoint(a, p.string());
    load_checkpoint(b, p.string());

    auto pa = a.parameters();
    auto pb = b.parameters();
    CHECK(pa.size() == pb.size());
    bool same = true;
    for (size_t i = 0; i < pa.size(); ++i)
        for (int64_t j = 0; j < pa[i].value().numel(); ++j)
            if (pa[i].value().data()[j] != pb[i].value().data()[j]) same = false;
    CHECK(same);

    const std::vector<int64_t> prompt = {1, 2, 3};
    CHECK(a.generate(prompt, 5) == b.generate(prompt, 5));

    // Configuration differente -> erreur
    const ModelConfig other{8, 8, 32, 2, 1, 32};
    Random r3(3);
    Model c(other, r3);
    CHECK_THROWS(load_checkpoint(c, p.string()));
    CHECK_THROWS(load_checkpoint(b, "fichier_inexistant.bin"));
    fs::remove_all(p.parent_path());
}

int main() {
    RUN_TEST(test_split_et_tailles);
    RUN_TEST(test_cibles_decalees);
    RUN_TEST(test_train_val_disjoints);
    RUN_TEST(test_erreurs);
    RUN_TEST(test_lecture_dossier);
    RUN_TEST(test_checkpoint_aller_retour);
    return TEST_SUMMARY();
}