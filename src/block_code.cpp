#include "fec_bench/block_code.hpp"

#include <stdexcept>

namespace fec_bench {

BlockCode::BlockCode(GaloisField field, int codeword_length, int message_length)
    : field_(field), codeword_length_(codeword_length), message_length_(message_length) {
  if (message_length < 1 || message_length > codeword_length) {
    throw std::invalid_argument(
        "a code needs 1 <= message_length <= codeword_length, got codeword_length=" +
        std::to_string(codeword_length) + ", message_length=" + std::to_string(message_length));
  }
}

void BlockCode::check_word(std::span<const Symbol> word, int expected, const char* what) const {
  if (word.size() != static_cast<std::size_t>(expected)) {
    throw std::invalid_argument(std::string(what) + " must have " + std::to_string(expected) +
                                " symbols, got " + std::to_string(word.size()));
  }
  for (Symbol symbol : word) {
    if (!field_.contains(symbol)) {
      throw std::invalid_argument(std::string(what) + " has a symbol outside " +
                                  field_.to_string());
    }
  }
}

DecodeResult BlockCode::decode_llr(std::span<const double> llr) const {
  if (llr.size() !=
      static_cast<std::size_t>(codeword_length_) * static_cast<std::size_t>(bits_per_symbol())) {
    throw std::invalid_argument("expected codeword_length * bits_per_symbol LLRs");
  }
  std::vector<Symbol> bits(llr.size());
  for (std::size_t index = 0; index < llr.size(); ++index) {
    bits[index] = llr[index] < 0.0 ? 1 : 0;
  }
  return decode(bits_to_symbols(bits, bits_per_symbol()));
}

std::vector<Symbol> symbols_to_bits(std::span<const Symbol> symbols, int bits_per_symbol) {
  if (bits_per_symbol < 1 || bits_per_symbol > 16) {
    throw std::invalid_argument("bits_per_symbol must be in [1, 16]");
  }
  std::vector<Symbol> bits;
  bits.reserve(symbols.size() * static_cast<std::size_t>(bits_per_symbol));
  for (Symbol symbol : symbols) {
    if (symbol >> bits_per_symbol) {
      throw std::invalid_argument("symbol does not fit in bits_per_symbol");
    }
    for (int bit = bits_per_symbol - 1; bit >= 0; --bit) {
      bits.push_back((symbol >> bit) & 1);
    }
  }
  return bits;
}

std::vector<Symbol> bits_to_symbols(std::span<const Symbol> bits, int bits_per_symbol) {
  if (bits_per_symbol < 1 || bits_per_symbol > 16) {
    throw std::invalid_argument("bits_per_symbol must be in [1, 16]");
  }
  const auto width = static_cast<std::size_t>(bits_per_symbol);
  if (bits.size() % width) {
    throw std::invalid_argument("bit count is not a multiple of bits_per_symbol");
  }
  std::vector<Symbol> symbols(bits.size() / width, 0);
  auto next = bits.begin();
  for (Symbol& symbol : symbols) {
    for (std::size_t count = 0; count < width; ++count, ++next) {
      if (*next > 1) {
        throw std::invalid_argument("bits must be 0 or 1");
      }
      symbol = static_cast<Symbol>((symbol << 1) | *next);
    }
  }
  return symbols;
}

}  // namespace fec_bench
