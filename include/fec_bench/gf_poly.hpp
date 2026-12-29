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
/// Use coeff(power) to get the coefficient of x^power.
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
  int degree() const noexcept { return static_cast<int>(coeffs_.size()) - 1; }

  bool is_zero() const noexcept { return coeffs_.empty(); }

  Symbol coeff(int power) const noexcept {
    return power >= 0 && power <= degree() ? coeffs_[static_cast<std::size_t>(power)] : Symbol{0};
  }

  Symbol leading() const noexcept { return coeff(degree()); }

  std::vector<Symbol> coeffs() const { return {coeffs_.rbegin(), coeffs_.rend()}; }

  Symbol eval(Symbol point) const noexcept;
  GFElement operator()(const GFElement& point) const;

  GFPoly scaled(Symbol factor) const;
  GFPoly monic() const;
  GFPoly derivative() const;               ///< Formal derivative.
  GFPoly truncated(int term_count) const;  ///< This polynomial mod x^term_count.
  std::pair<GFPoly, GFPoly> divmod(const GFPoly& divisor) const;

  friend GFPoly operator+(const GFPoly& left, const GFPoly& right);

  friend GFPoly operator-(const GFPoly& left, const GFPoly& right) { return left + right; }

  friend GFPoly operator*(const GFPoly& left, const GFPoly& right);

  friend GFPoly operator/(const GFPoly& left, const GFPoly& right) {
    return left.divmod(right).first;
  }

  friend GFPoly operator%(const GFPoly& left, const GFPoly& right) {
    return left.divmod(right).second;
  }

  friend bool operator==(const GFPoly& left, const GFPoly& right) noexcept {
    return left.field_ == right.field_ && left.coeffs_ == right.coeffs_;
  }

  std::string to_string() const;

 private:
  void trim();
  GaloisField field_;
  std::vector<Symbol> coeffs_;  // coeffs_[i] multiplies x^i; no leading zeros
};

/// Monic greatest common divisor.
GFPoly gcd(GFPoly left, GFPoly right);

/// Minimal polynomial over GF(2) of `beta`: the product of (x - c) over the
/// conjugates c = beta, beta^2, beta^4, ...
GFPoly minimal_polynomial(const GFElement& beta);

}  // namespace fec_bench
