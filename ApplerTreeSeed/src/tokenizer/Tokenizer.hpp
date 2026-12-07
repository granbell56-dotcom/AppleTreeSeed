#pragma once
#include <cstdint>
#include <string>
#include <vector>

namespace at {

// Tokenizer par octets : ids 0..255 = octets bruts (UTF-8 inclus),
// puis tokens speciaux : PAD=256, BOS=257, EOS=258, UNK=259.
class Tokenizer {
public:
    static constexpr int64_t PAD = 256;
    static constexpr int64_t BOS = 257;
    static constexpr int64_t EOS = 258;
    static constexpr int64_t UNK = 259;
    static constexpr int64_t VOCAB_SIZE = 260;

    // Texte -> ids. add_bos / add_eos ajoutent les tokens speciaux.
    std::vector<int64_t> encode(const std::string& text,
                                bool add_bos = false,
                                bool add_eos = false) const;

    // ids -> texte. Les tokens speciaux sont ignores ;
    // un id hors vocabulaire leve std::out_of_range.
    std::string decode(const std::vector<int64_t>& ids) const;

    int64_t vocab_size() const { return VOCAB_SIZE; }
    bool is_special(int64_t id) const { return id >= 256 && id < VOCAB_SIZE; }
};

}  // namespace at