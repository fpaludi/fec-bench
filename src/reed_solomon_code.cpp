#include "fec_bench/reed_solomon_code.hpp"

#include <bit>
#include <stdexcept>

namespace fec_bench {

namespace {

int checked_distance(int codeword_length, int message_length) {
  if (message_length < 1 || message_length >= codeword_length) {
    throw std::invalid_argument("Reed-Solomon codes need 1 <= message_length < codeword_length");
  }
  return codeword_length - message_length + 1;
}

GaloisField field_for_length(int codeword_length) {
  if (codeword_length < 3 || !std::has_single_bit(static_cast<unsigned>(codeword_length) + 1u)) {
    throw std::invalid_argument(
        "codeword_length is not 2^degree - 1: pass a field, or shorten a longer code");
  }
  return GaloisField(std::bit_width(static_cast<unsigned>(codeword_length)));
}

}  // namespace

ReedSolomonCode::ReedSolomonCode(int codeword_length, int message_length, GaloisField field,
                                 int first_root)
    : BCHCode(codeword_length,
              make_generator(field, field, codeword_length, first_root,
                             checked_distance(codeword_length, message_length)),
              field, first_root, checked_distance(codeword_length, message_length)) {}

ReedSolomonCode::ReedSolomonCode(int codeword_length, int message_length)
    : ReedSolomonCode(codeword_length, message_length, field_for_length(codeword_length)) {}

std::string ReedSolomonCode::name() const {
  return "RS(" + std::to_string(codeword_length()) + "," + std::to_string(message_length()) + ")";
}

std::vector<Symbol> ReedSolomonCode::error_values(std::span<const Symbol> syndromes,
                                                  const GFPoly& lambda,
                                                  const std::vector<int>& degrees) const {
  const GaloisField& field = locator_field();
  // Key equation: Omega(x) = S(x) Lambda(x) mod x^(delta-1).
  const GFPoly syndrome_poly = GFPoly::from_ascending(field, {syndromes.begin(), syndromes.end()});
  const GFPoly omega = (syndrome_poly * lambda).truncated(static_cast<int>(syndromes.size()));
  const GFPoly lambda_prime = lambda.derivative();

  // e = X^(1-b) Omega(X^-1) / Lambda'(X^-1). The roots of Lambda are distinct,
  // so Lambda' does not vanish at them.
  std::vector<Symbol> values;
  for (int degree : degrees) {
    const Symbol x_inv = beta_pow(-static_cast<std::int64_t>(degree));
    const Symbol shift =
        beta_pow(static_cast<std::int64_t>(degree) * (std::int64_t{1} - first_root()));
    values.push_back(field.mul(shift, field.div(omega.eval(x_inv), lambda_prime.eval(x_inv))));
  }
  return values;
}

}  // namespace fec_bench
