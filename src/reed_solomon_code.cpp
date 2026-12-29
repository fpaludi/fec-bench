#include "fec_bench/reed_solomon_code.hpp"

#include <bit>
#include <stdexcept>

namespace fec_bench {

namespace {

int checked_distance(int n, int k) {
  if (k < 1 || k >= n) throw std::invalid_argument("Reed-Solomon codes need 1 <= k < n");
  return n - k + 1;
}

GaloisField field_for_length(int n) {
  if (n < 3 || !std::has_single_bit(static_cast<unsigned>(n) + 1u))
    throw std::invalid_argument("n is not 2^m - 1: pass a field, or shorten a longer code");
  return GaloisField(std::bit_width(static_cast<unsigned>(n)));
}

}  // namespace

ReedSolomonCode::ReedSolomonCode(int n, int k, GaloisField field, int b)
    : BCHCode(n, make_generator(field, field, n, b, checked_distance(n, k)), field, b,
              checked_distance(n, k)) {}

ReedSolomonCode::ReedSolomonCode(int n, int k) : ReedSolomonCode(n, k, field_for_length(n)) {}

std::string ReedSolomonCode::name() const {
  return "RS(" + std::to_string(n()) + "," + std::to_string(k()) + ")";
}

std::vector<Symbol> ReedSolomonCode::error_values(std::span<const Symbol> s, const GFPoly& lambda,
                                                  const std::vector<int>& degrees) const {
  const GaloisField& gf = locator_field();
  // Key equation: Omega(x) = S(x) Lambda(x) mod x^(delta-1).
  const GFPoly syndrome_poly = GFPoly::from_ascending(gf, {s.begin(), s.end()});
  const GFPoly omega = (syndrome_poly * lambda).truncated(static_cast<int>(s.size()));
  const GFPoly lambda_prime = lambda.derivative();

  // e = X^(1-b) Omega(X^-1) / Lambda'(X^-1). The roots of Lambda are distinct,
  // so Lambda' does not vanish at them.
  std::vector<Symbol> values;
  for (int degree : degrees) {
    const Symbol x_inv = beta_pow(-static_cast<std::int64_t>(degree));
    const Symbol shift = beta_pow(static_cast<std::int64_t>(degree) * (1 - first_root()));
    values.push_back(gf.mul(shift, gf.div(omega.eval(x_inv), lambda_prime.eval(x_inv))));
  }
  return values;
}

}  // namespace fec_bench
