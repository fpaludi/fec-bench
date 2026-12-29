#pragma once

#include <cstdint>
#include <string>
#include <utility>
#include <vector>

#include "fec_bench/galois_field.hpp"

namespace fec_bench {

/// Polynomial over GF(2^m).
///
/// Lists of coefficients are written highest degree first, like codewords.
/// Use coeff(i) to get the coefficient of x^i.
class GFPoly {
 public:
  explicit GFPoly(GaloisField field, std::vector<Symbol> high_first = {});

  static GFPoly from_ascending(GaloisField field, std::vector<Symbol> low_first);
  /// Polynomial over GF(2) from a bit mask: 0b1011 is x^3 + x + 1.
  static GFPoly from_binary(std::uint64_t mask);
  static GFPoly monomial(GaloisField field, int degree, Symbol coeff = 1);
  static GFPoly from_roots(GaloisField field, const std::vector<Symbol>& roots);

  const GaloisField& field() const noexcept { return field_; }
  /// Degree, with -1 for the zero polynomial.
  int degree() const noexcept { return static_cast<int>(c_.size()) - 1; }
  bool is_zero() const noexcept { return c_.empty(); }
  Symbol coeff(int i) const noexcept {
    return i >= 0 && i <= degree() ? c_[static_cast<std::size_t>(i)] : Symbol{0};
  }
  Symbol leading() const noexcept { return coeff(degree()); }
  std::vector<Symbol> coeffs() const { return {c_.rbegin(), c_.rend()}; }

  Symbol eval(Symbol x) const noexcept;
  GFElement operator()(const GFElement& x) const;

  GFPoly scaled(Symbol s) const;
  GFPoly monic() const;
  GFPoly derivative() const;          ///< Formal derivative.
  GFPoly truncated(int n) const;      ///< This polynomial mod x^n.
  std::pair<GFPoly, GFPoly> divmod(const GFPoly& divisor) const;

  friend GFPoly operator+(const GFPoly& a, const GFPoly& b);
  friend GFPoly operator-(const GFPoly& a, const GFPoly& b) { return a + b; }
  friend GFPoly operator*(const GFPoly& a, const GFPoly& b);
  friend GFPoly operator/(const GFPoly& a, const GFPoly& b) { return a.divmod(b).first; }
  friend GFPoly operator%(const GFPoly& a, const GFPoly& b) { return a.divmod(b).second; }
  friend bool operator==(const GFPoly& a, const GFPoly& b) noexcept {
    return a.field_ == b.field_ && a.c_ == b.c_;
  }
  std::string to_string() const;

 private:
  void trim();
  GaloisField field_;
  std::vector<Symbol> c_;  // c_[i] multiplies x^i; no leading zeros
};

/// Monic greatest common divisor.
GFPoly gcd(GFPoly a, GFPoly b);

/// Minimal polynomial over GF(2) of `beta`: the product of (x - c) over the
/// conjugates c = beta, beta^2, beta^4, ...
GFPoly minimal_polynomial(const GFElement& beta);

}  // namespace fec_bench
