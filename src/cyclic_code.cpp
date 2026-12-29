#include "fec_bench/cyclic_code.hpp"

#include <algorithm>
#include <stdexcept>

namespace fec_bench {

GFPoly cyclic_check_poly(int n, const GFPoly& g) {
  if (n < 1) throw std::invalid_argument("n must be positive");
  if (g.is_zero()) throw std::invalid_argument("the generator polynomial is zero");
  const GaloisField& f = g.field();
  const auto [h, rem] = (GFPoly::monomial(f, n) + GFPoly(f, {1})).divmod(g.monic());
  if (!rem.is_zero())
    throw std::invalid_argument("g(x) does not divide x^" + std::to_string(n) + " - 1");
  return h;
}

CyclicCode::CyclicCode(int n, const GFPoly& g)
    : LinearBlockCode(g.field(), n, n - g.degree()),
      g_poly_(g.monic()),
      h_poly_(cyclic_check_poly(n, g)) {}

std::string CyclicCode::name() const {
  return "Cyclic(" + std::to_string(n()) + "," + std::to_string(k()) + ")";
}

std::vector<Symbol> CyclicCode::encode(std::span<const Symbol> message) const {
  check_word(message, k(), "message");
  const auto r = static_cast<std::size_t>(n() - k());
  std::vector<Symbol> word(message.begin(), message.end());
  if (r == 0) return word;

  // Division register: reg[0] holds the coefficient of x^(r-1).
  std::vector<Symbol> g_low(r), reg(r, 0);
  for (std::size_t i = 0; i < r; ++i) g_low[i] = g_poly_.coeff(static_cast<int>(r - 1 - i));
  for (Symbol m : message) {
    const Symbol feedback = m ^ reg[0];
    std::shift_left(reg.begin(), reg.end(), 1);
    reg[r - 1] = 0;
    if (feedback == 0) continue;
    for (std::size_t i = 0; i < r; ++i) reg[i] ^= field().mul(feedback, g_low[i]);
  }
  word.insert(word.end(), reg.begin(), reg.end());
  return word;
}

GFMatrix CyclicCode::generator_matrix_from_poly(int n, const GFPoly& generator, bool systematic) {
  cyclic_check_poly(n, generator);  // validates
  const GFPoly g = generator.monic();
  const GaloisField& f = g.field();
  const int r = g.degree(), k = n - r;
  GFMatrix out(f, static_cast<std::size_t>(k), static_cast<std::size_t>(n));
  // The column of degree d is n-1-d.
  if (!systematic) {
    for (int i = 0; i < k; ++i)  // row i is x^(k-1-i) g(x)
      for (int d = 0; d <= r; ++d)
        out(static_cast<std::size_t>(i), static_cast<std::size_t>(n - 1 - (k - 1 - i + d))) = g.coeff(d);
    return out;
  }
  // From the last row up, the parity of row i is x^(r+k-1-i) mod g(x).
  GFPoly rem = GFPoly::monomial(f, r) % g;
  for (int i = k - 1; i >= 0; --i) {
    out(static_cast<std::size_t>(i), static_cast<std::size_t>(i)) = 1;
    for (int d = 0; d < r; ++d)
      out(static_cast<std::size_t>(i), static_cast<std::size_t>(n - 1 - d)) = rem.coeff(d);
    rem = (rem * GFPoly::monomial(f, 1)) % g;
  }
  return out;
}

GFMatrix CyclicCode::parity_check_matrix_from_poly(int n, const GFPoly& g, bool systematic) {
  const GFPoly h = cyclic_check_poly(n, g);
  const int r = g.degree(), k = n - r;
  GFMatrix out(g.field(), static_cast<std::size_t>(r), static_cast<std::size_t>(n));
  if (!systematic) {
    // c(x) h(x) = 0 mod x^n - 1, so sum_i c_i h_(j-i) = 0 for j = k..n-1.
    for (int row = 0; row < r; ++row) {
      const int j = n - 1 - row;
      for (int i = j - k; i <= j; ++i)
        out(static_cast<std::size_t>(row), static_cast<std::size_t>(n - 1 - i)) = h.coeff(j - i);
    }
    return out;
  }
  const GFMatrix gm = generator_matrix_from_poly(n, g, true);
  for (int row = 0; row < r; ++row) {
    const auto i = static_cast<std::size_t>(row), kk = static_cast<std::size_t>(k);
    for (std::size_t j = 0; j < kk; ++j) out(i, j) = gm(j, kk + i);
    out(i, kk + i) = 1;
  }
  return out;
}

GFMatrix CyclicCode::build_generator_matrix() const { return generator_matrix_from_poly(n(), g_poly_); }
GFMatrix CyclicCode::build_parity_check_matrix() const {
  return parity_check_matrix_from_poly(n(), g_poly_);
}

}  // namespace fec_bench
