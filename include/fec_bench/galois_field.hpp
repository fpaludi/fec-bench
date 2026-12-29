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
  /// `primitive_poly` is the bit mask of the polynomial, x^m term included
  /// (x^8+x^4+x^3+x^2+1 is 0x11D). Zero selects the default for that
  /// degree. Throws std::invalid_argument if the polynomial is not primitive.
  explicit GaloisField(int degree, std::uint32_t primitive_poly = 0);

  static std::uint32_t default_primitive_poly(int degree);

  int degree() const noexcept { return tables_->degree; }

  /// Number of elements, q = 2^m.
  std::uint32_t order() const noexcept { return tables_->order; }

  std::uint32_t primitive_poly() const noexcept { return tables_->poly; }

  bool contains(std::uint64_t value) const noexcept { return value < tables_->order; }

  // Arithmetic on raw symbols. Operands must already belong to the field.
  static Symbol add(Symbol left, Symbol right) noexcept { return left ^ right; }

  Symbol mul(Symbol left, Symbol right) const noexcept {
    if (left == 0 || right == 0) {
      return 0;
    }
    return tables_->exp[tables_->log[left] + tables_->log[right]];
  }

  Symbol inv(Symbol value) const;                        ///< Throws std::domain_error for 0.
  Symbol div(Symbol dividend, Symbol divisor) const;     ///< Throws std::domain_error for 0.
  Symbol pow(Symbol base, std::int64_t exponent) const;  ///< 0^0 = 1; 0^negative throws.
  int log(Symbol value) const;                           ///< Discrete log base a, in [0, q-2].
  Symbol exp(std::int64_t exponent) const noexcept;      ///< alpha^exponent, of any sign.

  GFElement operator()(std::uint32_t value) const;  ///< Checked element.
  GFElement alpha() const;                          ///< The primitive element.

  friend bool operator==(const GaloisField& left, const GaloisField& right) noexcept {
    return left.tables_ == right.tables_;
  }

  std::string to_string() const;

 private:
  struct Tables {
    int degree;
    std::uint32_t order;
    std::uint32_t poly;
    std::vector<Symbol> exp;         // alpha^i for i in [0, 2(q-1)): no modulo in mul
    std::vector<std::uint32_t> log;  // log[0] is unused
  };

  static const Tables* tables_for(int degree, std::uint32_t poly);
  const Tables* tables_;
};

/// A field element that knows its field, with the usual operators.
class GFElement {
 public:
  GFElement(GaloisField field, std::uint32_t value);

  const GaloisField& field() const noexcept { return field_; }

  Symbol value() const noexcept { return value_; }

  bool is_zero() const noexcept { return value_ == 0; }

  GFElement inv() const { return {field_, field_.inv(value_)}; }

  GFElement pow(std::int64_t exponent) const { return {field_, field_.pow(value_, exponent)}; }

  int log() const { return field_.log(value_); }

  /// Smallest positive power of this element that is 1.
  int multiplicative_order() const;

  friend GFElement operator+(const GFElement& left, const GFElement& right);
  friend GFElement operator-(const GFElement& left, const GFElement& right);
  friend GFElement operator*(const GFElement& left, const GFElement& right);
  friend GFElement operator/(const GFElement& left, const GFElement& right);

  GFElement operator-() const { return *this; }  // characteristic 2

  friend bool operator==(const GFElement& left, const GFElement& right) noexcept {
    return left.field_ == right.field_ && left.value_ == right.value_;
  }

  std::string to_string() const;

 private:
  GaloisField field_;
  Symbol value_;
};

/// Throws std::invalid_argument unless both fields are the same.
void require_same_field(const GaloisField& left, const GaloisField& right);

}  // namespace fec_bench
