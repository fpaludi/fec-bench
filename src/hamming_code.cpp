#include "fec_bench/hamming_code.hpp"

#include <stdexcept>

namespace fec_bench {

namespace {
int checked_r(int r) {
  if (r < 2 || r > 16) throw std::invalid_argument("Hamming codes need 2 <= r <= 16");
  return r;
}
}  // namespace

HammingCode::HammingCode(int r, std::uint32_t primitive_poly)
    : LinearBlockCode{GaloisField(1), (1 << checked_r(r)) - 1, (1 << r) - 1 - r},
      locator_(r, primitive_poly) {}

std::string HammingCode::name() const {
  return "Hamming(" + std::to_string(n()) + "," + std::to_string(k()) + ")";
}

GFMatrix HammingCode::build_parity_check_matrix() const {
  const auto cols = static_cast<std::size_t>(n()), rows = static_cast<std::size_t>(r());
  GFMatrix h(field(), rows, cols);
  for (std::size_t c = 0; c < cols; ++c) {
    const Symbol locator = locator_.exp(static_cast<std::int64_t>(cols - 1 - c));
    for (std::size_t row = 0; row < rows; ++row) h(row, c) = (locator >> (rows - 1 - row)) & 1;
  }
  return h;  // its last r columns are the identity
}

Symbol HammingCode::locator_sum(std::span<const Symbol> bits) const {
  Symbol sum = 0;
  int degree = n() - 1;
  for (Symbol bit : bits) {
    if (bit) sum ^= locator_.exp(degree);
    --degree;
  }
  return sum;
}

std::vector<Symbol> HammingCode::encode(std::span<const Symbol> message) const {
  check_word(message, k(), "message");
  std::vector<Symbol> word(message.begin(), message.end());
  const Symbol parity = locator_sum(message);
  for (int b = r() - 1; b >= 0; --b) word.push_back((parity >> b) & 1);
  return word;
}

DecodeResult HammingCode::decode(std::span<const Symbol> received) const {
  check_word(received, n(), "received word");
  std::vector<Symbol> word(received.begin(), received.end());
  const Symbol s = locator_sum(word);
  if (s != 0) word[static_cast<std::size_t>(n() - 1 - locator_.log(s))] ^= 1;
  auto message = extract_message(word);
  return {std::move(message), std::move(word), s != 0 ? 1 : 0, true};
}

}  // namespace fec_bench
