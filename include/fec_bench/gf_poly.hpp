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
  /// Makes a polynomial from its coefficients.
  ///
  /// @param field Field of the coefficients.
  /// @param high_first Coefficients, highest degree first. Leading zeros are
  ///     dropped, and an empty list gives the zero polynomial.
  /// @throws std::invalid_argument If a coefficient is not in the field.
  explicit GFPoly(GaloisField field, std::vector<Symbol> high_first = {});

  /// Makes a polynomial from coefficients in the opposite order.
  ///
  /// @param field Field of the coefficients.
  /// @param low_first Coefficients, constant term first.
  /// @return The polynomial.
  /// @throws std::invalid_argument If a coefficient is not in the field.
  static GFPoly from_ascending(GaloisField field, std::vector<Symbol> low_first);

  /// Makes a polynomial over GF(2).
  ///
  /// @param mask Bit i is the coefficient of x^i: 0b1011 is x^3 + x + 1.
  /// @return The polynomial.
  static GFPoly from_binary(std::uint64_t mask);

  /// Makes a polynomial with a single term.
  ///
  /// @param field Field of the coefficient.
  /// @param degree Power of x, not negative.
  /// @param coeff Coefficient of that power.
  /// @return The polynomial coeff * x^degree.
  /// @throws std::invalid_argument If degree is negative or coeff is not in the field.
  static GFPoly monomial(GaloisField field, int degree, Symbol coeff = 1);

  /// Makes the monic polynomial with the given roots.
  ///
  /// @param field Field of the roots.
  /// @param roots Roots. A repeated one counts with its multiplicity.
  /// @return The product of (x - root) over the roots.
  /// @throws std::invalid_argument If a root is not in the field.
  static GFPoly from_roots(GaloisField field, const std::vector<Symbol>& roots);

  /// Field of the coefficients.
  const GaloisField& field() const noexcept { return field_; }

  /// Degree, with -1 for the zero polynomial.
  int degree() const noexcept { return static_cast<int>(coeffs_.size()) - 1; }

  /// True for the zero polynomial.
  bool is_zero() const noexcept { return coeffs_.empty(); }

  /// Coefficient of one power of x.
  ///
  /// @param power Power of x. Any integer is valid.
  /// @return The coefficient, zero outside [0, degree()].
  Symbol coeff(int power) const noexcept {
    return power >= 0 && power <= degree() ? coeffs_[static_cast<std::size_t>(power)] : Symbol{0};
  }

  /// Coefficient of the highest power, or zero for the zero polynomial.
  Symbol leading() const noexcept { return coeff(degree()); }

  /// Coefficients, highest degree first. Empty for the zero polynomial.
  std::vector<Symbol> coeffs() const { return {coeffs_.rbegin(), coeffs_.rend()}; }

  /// Evaluates the polynomial at a raw symbol, which is not checked.
  ///
  /// @param point Symbol of the field.
  /// @return The value at that point.
  Symbol eval(Symbol point) const noexcept;

  /// Evaluates the polynomial at an element.
  ///
  /// @param point Element of the same field.
  /// @return The value at that point.
  /// @throws std::invalid_argument If the fields differ.
  GFElement operator()(const GFElement& point) const;

  /// Multiplies every coefficient by a constant.
  ///
  /// @param factor Symbol of the field. It is not checked.
  /// @return The scaled polynomial.
  GFPoly scaled(Symbol factor) const;

  /// Scales the polynomial so that its leading coefficient is 1.
  ///
  /// @return The monic polynomial, or zero for the zero polynomial.
  GFPoly monic() const;

  /// Formal derivative.
  ///
  /// @return The derivative. Terms of even degree vanish, as the characteristic is 2.
  GFPoly derivative() const;

  /// Keeps the terms of lowest degree.
  ///
  /// @param term_count Number of terms to keep.
  /// @return This polynomial mod x^term_count.
  GFPoly truncated(int term_count) const;

  /// Divides with remainder.
  ///
  /// @param divisor Nonzero polynomial over the same field.
  /// @return The quotient and the remainder.
  /// @throws std::invalid_argument If the fields differ.
  /// @throws std::domain_error If divisor is zero.
  std::pair<GFPoly, GFPoly> divmod(const GFPoly& divisor) const;

  /// Sum. Throws std::invalid_argument if the fields differ.
  friend GFPoly operator+(const GFPoly& left, const GFPoly& right);

  /// Difference, equal to the sum.
  friend GFPoly operator-(const GFPoly& left, const GFPoly& right) { return left + right; }

  /// Product. Throws std::invalid_argument if the fields differ.
  friend GFPoly operator*(const GFPoly& left, const GFPoly& right);

  /// Quotient of divmod(), with the same exceptions.
  friend GFPoly operator/(const GFPoly& left, const GFPoly& right) {
    return left.divmod(right).first;
  }

  /// Remainder of divmod(), with the same exceptions.
  friend GFPoly operator%(const GFPoly& left, const GFPoly& right) {
    return left.divmod(right).second;
  }

  /// Polynomials are equal if their fields and coefficients are.
  friend bool operator==(const GFPoly& left, const GFPoly& right) noexcept {
    return left.field_ == right.field_ && left.coeffs_ == right.coeffs_;
  }

  /// Readable form, such as "x^3 + 5x + 1".
  std::string to_string() const;

 private:
  void trim();
  GaloisField field_;
  std::vector<Symbol> coeffs_;  // coeffs_[i] multiplies x^i; no leading zeros
};

/// Greatest common divisor, by Euclid's algorithm.
///
/// @param left First polynomial.
/// @param right Second polynomial, over the same field.
/// @return The monic greatest common divisor, or zero if both are zero.
/// @throws std::invalid_argument If the fields differ.
GFPoly gcd(GFPoly left, GFPoly right);

/// Minimal polynomial over GF(2) of an element.
///
/// It is the product of (x - c) over the conjugates c = beta, beta^2, beta^4, ...
///
/// @param beta Element of any field.
/// @return The minimal polynomial, with coefficients in GF(2).
GFPoly minimal_polynomial(const GFElement& beta);

}  // namespace fec_bench
