#include "fec_bench/block_code.hpp"

#include <stdexcept>

namespace fec_bench {

BlockCode::BlockCode(GaloisField field, int n, int k) : field_(field), n_(n), k_(k) {
  if (k < 1 || k > n)
    throw std::invalid_argument("a code needs 1 <= k <= n, got n=" + std::to_string(n) +
                                ", k=" + std::to_string(k));
}

void BlockCode::check_word(std::span<const Symbol> word, int expected, const char* what) const {
  if (word.size() != static_cast<std::size_t>(expected))
    throw std::invalid_argument(std::string(what) + " must have " + std::to_string(expected) +
                                " symbols, got " + std::to_string(word.size()));
  for (Symbol s : word)
    if (!field_.contains(s))
      throw std::invalid_argument(std::string(what) + " has a symbol outside " + field_.to_string());
}

DecodeResult BlockCode::decode_llr(std::span<const double> llr) const {
  if (llr.size() != static_cast<std::size_t>(n_) * static_cast<std::size_t>(bits_per_symbol()))
    throw std::invalid_argument("expected n * bits_per_symbol LLRs");
  std::vector<Symbol> bits(llr.size());
  for (std::size_t i = 0; i < llr.size(); ++i) bits[i] = llr[i] < 0.0 ? 1 : 0;
  return decode(bits_to_symbols(bits, bits_per_symbol()));
}

std::vector<Symbol> symbols_to_bits(std::span<const Symbol> symbols, int m) {
  if (m < 1 || m > 16) throw std::invalid_argument("bits_per_symbol must be in [1, 16]");
  std::vector<Symbol> bits;
  bits.reserve(symbols.size() * static_cast<std::size_t>(m));
  for (Symbol s : symbols) {
    if (s >> m) throw std::invalid_argument("symbol does not fit in bits_per_symbol");
    for (int b = m - 1; b >= 0; --b) bits.push_back((s >> b) & 1);
  }
  return bits;
}

std::vector<Symbol> bits_to_symbols(std::span<const Symbol> bits, int m) {
  if (m < 1 || m > 16) throw std::invalid_argument("bits_per_symbol must be in [1, 16]");
  const auto width = static_cast<std::size_t>(m);
  if (bits.size() % width) throw std::invalid_argument("bit count is not a multiple of bits_per_symbol");
  std::vector<Symbol> symbols(bits.size() / width, 0);
  for (std::size_t i = 0; i < bits.size(); ++i) {
    if (bits[i] > 1) throw std::invalid_argument("bits must be 0 or 1");
    Symbol& s = symbols[i / width];
    s = static_cast<Symbol>((s << 1) | bits[i]);
  }
  return symbols;
}

}  // namespace fec_bench
