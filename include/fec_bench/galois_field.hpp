#pragma once

#include <cstdint>
#include <string>
#include <vector>

namespace fec_bench {

/// Integer representation of a field element: bit i is the coefficient of x^i
/// in the polynomial basis {1, a, a^2, ...}, a being the primitive element.
using Symbol = std::uint16_t;

class GFElement;

/// The finite field GF(2^m), 1 <= m <= 16, built from a primitive polynomial.
///
/// A GaloisField is a light handle. The log/antilog tables are created once
/// per (m, primitive polynomial) and shared for the life of the process, so
/// copies are free and equality is a pointer comparison.
class GaloisField {
 public:
  /// Builds the field, or reuses the tables of an identical one.
  ///
  /// @param degree Degree m of the field, from 1 to 16.
  /// @param primitive_poly Bit mask of the primitive polynomial, x^m term included:
  ///     x^8+x^4+x^3+x^2+1 is 0x11D. Zero selects the default for that degree.
  /// @throws std::invalid_argument If the degree is out of range, or the polynomial
  ///     is not primitive or has another degree.
  explicit GaloisField(int degree, std::uint32_t primitive_poly = 0);

  /// Primitive polynomial used when none is given.
  ///
  /// @param degree Degree m of the field, from 1 to 16.
  /// @return The bit mask of the polynomial.
  /// @throws std::invalid_argument If the degree is out of range.
  static std::uint32_t default_primitive_poly(int degree);

  /// Degree m of the field: its elements have m bits.
  int degree() const noexcept { return tables_->degree; }

  /// Number of elements, 2^m.
  std::uint32_t order() const noexcept { return tables_->order; }

  /// Bit mask of the primitive polynomial.
  std::uint32_t primitive_poly() const noexcept { return tables_->poly; }

  /// Tells whether an integer represents an element of the field.
  ///
  /// @param value Integer to check.
  /// @return True if value < order().
  bool contains(std::uint64_t value) const noexcept { return value < tables_->order; }

  // Arithmetic on raw symbols. Operands must already belong to the field.

  /// Adds two raw symbols. Subtraction is the same operation.
  ///
  /// The operands of this and the other raw operations must already belong to the
  /// field. They are not checked.
  ///
  /// @param left First term.
  /// @param right Second term.
  /// @return The sum.
  static Symbol add(Symbol left, Symbol right) noexcept { return left ^ right; }

  /// Multiplies two raw symbols.
  ///
  /// @param left First factor.
  /// @param right Second factor.
  /// @return The product.
  Symbol mul(Symbol left, Symbol right) const noexcept {
    return tables_->exp[tables_->log[left] + tables_->log[right]];
  }

  /// Multiplicative inverse of a raw symbol.
  ///
  /// @param value Symbol to invert.
  /// @return The inverse.
  /// @throws std::domain_error If value is zero.
  Symbol inv(Symbol value) const;

  /// Divides two raw symbols.
  ///
  /// @param dividend Symbol to divide.
  /// @param divisor Symbol to divide by.
  /// @return The quotient.
  /// @throws std::domain_error If divisor is zero.
  Symbol div(Symbol dividend, Symbol divisor) const;

  /// Raises a raw symbol to an integer power.
  ///
  /// @param base Symbol to raise.
  /// @param exponent Exponent of any sign. Zero to the power of zero is one.
  /// @return The power.
  /// @throws std::domain_error If base is zero and exponent is negative.
  Symbol pow(Symbol base, std::int64_t exponent) const;

  /// Discrete logarithm to the base alpha.
  ///
  /// @param value Symbol whose logarithm is wanted.
  /// @return The exponent in [0, order() - 2] that gives value.
  /// @throws std::domain_error If value is zero.
  int log(Symbol value) const;

  /// Power of the primitive element alpha.
  ///
  /// @param exponent Exponent of any sign.
  /// @return alpha^exponent.
  Symbol exp(std::int64_t exponent) const noexcept;

  /// Makes an element that knows its field.
  ///
  /// @param value Integer representation of the element.
  /// @return The element.
  /// @throws std::invalid_argument If value is not in the field.
  GFElement operator()(std::uint32_t value) const;

  /// The primitive element, whose powers give every nonzero element.
  GFElement alpha() const;

  /// Fields are equal if they have the same degree and primitive polynomial.
  friend bool operator==(const GaloisField& left, const GaloisField& right) noexcept {
    return left.tables_ == right.tables_;
  }

  /// Readable form, such as "GF(2^3, x^3 + x + 1)".
  std::string to_string() const;

 private:
  struct Tables {
    int degree;
    std::uint32_t order;
    std::uint32_t poly;
    // alpha^i for i in [0, 2(q-1)), so mul needs no modulo, and zeros from there on.
    // log[0] points to the first zero, so mul needs no special case for zero either.
    std::vector<Symbol> exp;
    std::vector<std::uint32_t> log;
  };

  static const Tables* tables_for(int degree, std::uint32_t poly);
  const Tables* tables_;
};

/// A field element that knows its field, with the usual operators.
class GFElement {
 public:
  /// Makes an element of a field.
  ///
  /// @param field Field of the element.
  /// @param value Integer representation of the element.
  /// @throws std::invalid_argument If value is not in the field.
  GFElement(GaloisField field, std::uint32_t value);

  /// Field of the element.
  const GaloisField& field() const noexcept { return field_; }

  /// Integer representation of the element.
  Symbol value() const noexcept { return value_; }

  /// True for the zero element.
  bool is_zero() const noexcept { return value_ == 0; }

  /// Multiplicative inverse.
  ///
  /// @return The inverse.
  /// @throws std::domain_error If the element is zero.
  GFElement inv() const { return {field_, field_.inv(value_)}; }

  /// Raises the element to an integer power.
  ///
  /// @param exponent Exponent of any sign. Zero to the power of zero is one.
  /// @return The power.
  /// @throws std::domain_error If the element is zero and exponent is negative.
  GFElement pow(std::int64_t exponent) const { return {field_, field_.pow(value_, exponent)}; }

  /// Discrete logarithm to the base alpha.
  ///
  /// @return The exponent in [0, order - 2], for a field of that order.
  /// @throws std::domain_error If the element is zero.
  int log() const { return field_.log(value_); }

  /// Smallest positive power of this element that is 1.
  ///
  /// @return The multiplicative order.
  /// @throws std::domain_error If the element is zero.
  int multiplicative_order() const;

  /// Sum. Throws std::invalid_argument if the fields differ.
  friend GFElement operator+(const GFElement& left, const GFElement& right);

  /// Difference, equal to the sum. Throws std::invalid_argument if the fields differ.
  friend GFElement operator-(const GFElement& left, const GFElement& right);

  /// Product. Throws std::invalid_argument if the fields differ.
  friend GFElement operator*(const GFElement& left, const GFElement& right);

  /// Quotient. Throws std::invalid_argument if the fields differ, and
  /// std::domain_error if the divisor is zero.
  friend GFElement operator/(const GFElement& left, const GFElement& right);

  /// Opposite: the element itself, as the characteristic is 2.
  GFElement operator-() const { return *this; }  // characteristic 2

  /// Elements are equal if both their field and their value are.
  friend bool operator==(const GFElement& left, const GFElement& right) noexcept {
    return left.field_ == right.field_ && left.value_ == right.value_;
  }

  /// Readable form, such as "5 in GF(2^3)".
  std::string to_string() const;

 private:
  GaloisField field_;
  Symbol value_;
};

/// Checks that two operands can be combined.
///
/// @param left Field of the first operand.
/// @param right Field of the second operand.
/// @throws std::invalid_argument If the fields differ.
void require_same_field(const GaloisField& left, const GaloisField& right);

}  // namespace fec_bench
