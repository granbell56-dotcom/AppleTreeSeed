#include "tokenizer/Tokenizer.hpp"

#include <stdexcept>

namespace at {

std::vector<int64_t> Tokenizer::encode(const std::string& text,
                                       bool add_bos, bool add_eos) const {
    std::vector<int64_t> ids;
    ids.reserve(text.size() + 2);
    if (add_bos) ids.push_back(BOS);
    for (unsigned char c : text) ids.push_back(static_cast<int64_t>(c));
    if (add_eos) ids.push_back(EOS);
    return ids;
}

std::string Tokenizer::decode(const std::vector<int64_t>& ids) const {
    std::string out;
    out.reserve(ids.size());
    for (int64_t id : ids) {
        if (id < 0 || id >= VOCAB_SIZE)
            throw std::out_of_range("Tokenizer::decode: id hors vocabulaire");
        if (id < 256) out.push_back(static_cast<char>(static_cast<unsigned char>(id)));
        // tokens speciaux : ignores
    }
    return out;
}

}  // namespace at