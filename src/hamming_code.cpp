#include "fec_bench/hamming_code.hpp"

#include <stdexcept>

namespace fec_bench {

namespace {
int checked_parity_bits(int parity_bits) {
  if (parity_bits < 2 || parity_bits > 16) {
    throw std::invalid_argument("Hamming codes need 2 <= parity_bits <= 16");
  }
  return parity_bits;
}
}  // namespace

HammingCode::HammingCode(int parity_bits, std::uint32_t primitive_poly)
    : LinearBlockCode{GaloisField(1), (1 << checked_parity_bits(parity_bits)) - 1,
                      (1 << parity_bits) - 1 - parity_bits},
      locator_(parity_bits, primitive_poly) {}

std::string HammingCode::name() const {
  return "Hamming(" + std::to_string(codeword_length()) + "," + std::to_string(message_length()) +
         ")";
}

GFMatrix HammingCode::build_parity_check_matrix() const {
  const auto cols = static_cast<std::size_t>(codeword_length());
  const auto rows = static_cast<std::size_t>(parity_bits());
  GFMatrix parity_check(field(), rows, cols);
  for (std::size_t col = 0; col < cols; ++col) {
    const Symbol locator = locator_.exp(static_cast<std::int64_t>(cols - 1 - col));
    for (std::size_t row = 0; row < rows; ++row) {
      parity_check(row, col) = (locator >> (rows - 1 - row)) & 1;
    }
  }
  return parity_check;  // its last r columns are the identity
}

Symbol HammingCode::locator_sum(std::span<const Symbol> bits) const {
  Symbol sum = 0;
  int degree = codeword_length() - 1;
  for (Symbol bit : bits) {
    if (bit) {
      sum ^= locator_.exp(degree);
    }
    --degree;
  }
  return sum;
}

std::vector<Symbol> HammingCode::encode(std::span<const Symbol> message) const {
  check_word(message, message_length(), "message");
  std::vector<Symbol> word(message.begin(), message.end());
  const Symbol parity = locator_sum(message);
  for (int bit = parity_bits() - 1; bit >= 0; --bit) {
    word.push_back((parity >> bit) & 1);
  }
  return word;
}

DecodeResult HammingCode::decode(std::span<const Symbol> received) const {
  check_word(received, codeword_length(), "received word");
  std::vector<Symbol> word(received.begin(), received.end());
  const Symbol error_locator = locator_sum(word);
  if (error_locator != 0) {
    word[static_cast<std::size_t>(codeword_length() - 1 - locator_.log(error_locator))] ^= 1;
  }
  auto message = extract_message(word);
  return {std::move(message), std::move(word), error_locator != 0 ? 1 : 0, true};
}

}  // namespace fec_bench
