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
  /// (x^8+x^4+x^3+x^2+1 is 0x11D). Zero selects the default for that m.
  /// Throws std::invalid_argument if the polynomial is not primitive.
  explicit GaloisField(int m, std::uint32_t primitive_poly = 0);

  static std::uint32_t default_primitive_poly(int m);

  int m() const noexcept { return tables_->m; }
  /// Number of elements, q = 2^m.
  std::uint32_t order() const noexcept { return tables_->q; }
  std::uint32_t primitive_poly() const noexcept { return tables_->poly; }
  bool contains(std::uint64_t value) const noexcept { return value < tables_->q; }

  // Arithmetic on raw symbols. Operands must already belong to the field.
  static Symbol add(Symbol a, Symbol b) noexcept { return a ^ b; }
  Symbol mul(Symbol a, Symbol b) const noexcept {
    if (a == 0 || b == 0) return 0;
    return tables_->exp[tables_->log[a] + tables_->log[b]];
  }
  Symbol inv(Symbol a) const;               ///< Throws std::domain_error for 0.
  Symbol div(Symbol a, Symbol b) const;     ///< Throws std::domain_error for b = 0.
  Symbol pow(Symbol a, std::int64_t e) const;  ///< 0^0 = 1; 0^negative throws.
  int log(Symbol a) const;                  ///< Discrete log base a, in [0, q-2].
  Symbol exp(std::int64_t e) const noexcept;   ///< alpha^e, for any integer e.

  GFElement operator()(std::uint32_t value) const;  ///< Checked element.
  GFElement alpha() const;                          ///< The primitive element.

  friend bool operator==(const GaloisField& a, const GaloisField& b) noexcept {
    return a.tables_ == b.tables_;
  }
  std::string to_string() const;

 private:
  struct Tables {
    int m;
    std::uint32_t q;
    std::uint32_t poly;
    std::vector<Symbol> exp;         // alpha^i for i in [0, 2(q-1)): no modulo in mul
    std::vector<std::uint32_t> log;  // log[0] is unused
  };
  static const Tables* tables_for(int m, std::uint32_t poly);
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
  GFElement pow(std::int64_t e) const { return {field_, field_.pow(value_, e)}; }
  int log() const { return field_.log(value_); }
  /// Smallest e > 0 with this^e = 1.
  int multiplicative_order() const;

  friend GFElement operator+(const GFElement& a, const GFElement& b);
  friend GFElement operator-(const GFElement& a, const GFElement& b);
  friend GFElement operator*(const GFElement& a, const GFElement& b);
  friend GFElement operator/(const GFElement& a, const GFElement& b);
  GFElement operator-() const { return *this; }  // characteristic 2
  friend bool operator==(const GFElement& a, const GFElement& b) noexcept {
    return a.field_ == b.field_ && a.value_ == b.value_;
  }
  std::string to_string() const;

 private:
  GaloisField field_;
  Symbol value_;
};

/// Throws std::invalid_argument unless both fields are the same.
void require_same_field(const GaloisField& a, const GaloisField& b);

}  // namespace fec_bench
