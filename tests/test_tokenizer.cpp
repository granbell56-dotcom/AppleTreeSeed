#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

#include "tokenizer/Tokenizer.hpp"

using namespace at;

static int g_ok = 0, g_fail = 0;
#define CHECK(cond)                                                        \
    do {                                                                   \
        if (cond) ++g_ok;                                                  \
        else { ++g_fail; std::cerr << "ECHEC ligne " << __LINE__ << ": " #cond "\n"; } \
    } while (0)

static void test_ascii() {
    std::cout << "[ RUN ] test_ascii\n";
    Tokenizer tok;
    auto ids = tok.encode("Abc");
    CHECK(ids.size() == 3);
    CHECK(ids[0] == 65 && ids[1] == 98 && ids[2] == 99);
    CHECK(tok.decode(ids) == "Abc");
}

static void test_utf8_aller_retour() {
    std::cout << "[ RUN ] test_utf8_aller_retour\n";
    Tokenizer tok;
    const std::string s = "h\xC3\xA9llo \xE2\x82\xAC \xF0\x9F\x8C\xB3";  // héllo € 🌳
    auto ids = tok.encode(s);
    CHECK(ids.size() == s.size());
    for (int64_t id : ids) CHECK(id >= 0 && id < 256);
    CHECK(tok.decode(ids) == s);
}

static void test_speciaux() {
    std::cout << "[ RUN ] test_speciaux\n";
    Tokenizer tok;
    auto ids = tok.encode("a", true, true);
    CHECK(ids.size() == 3);
    CHECK(ids.front() == Tokenizer::BOS);
    CHECK(ids.back() == Tokenizer::EOS);
    CHECK(tok.decode(ids) == "a");  // speciaux ignores au decodage
    CHECK(tok.is_special(Tokenizer::PAD));
    CHECK(!tok.is_special(65));
    CHECK(tok.vocab_size() == 260);
}

static void test_vide_et_zero() {
    std::cout << "[ RUN ] test_vide_et_zero\n";
    Tokenizer tok;
    CHECK(tok.encode("").empty());
    CHECK(tok.decode({}).empty());
    std::string s(1, '\0');
    auto ids = tok.encode(s);
    CHECK(ids.size() == 1 && ids[0] == 0);
    CHECK(tok.decode(ids) == s);
}

static void test_hors_vocab() {
    std::cout << "[ RUN ] test_hors_vocab\n";
    Tokenizer tok;
    bool thrown = false;
    try { tok.decode({65, 999}); } catch (const std::out_of_range&) { thrown = true; }
    CHECK(thrown);
    thrown = false;
    try { tok.decode({-1}); } catch (const std::out_of_range&) { thrown = true; }
    CHECK(thrown);
}

int main() {
    test_ascii();
    test_utf8_aller_retour();
    test_speciaux();
    test_vide_et_zero();
    test_hors_vocab();
    std::cout << "\n=== " << g_ok << " OK, " << g_fail << " echec(s) ===\n";
    return g_fail == 0 ? 0 : 1;
}