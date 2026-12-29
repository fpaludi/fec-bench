#include "fec_bench/gf_poly.hpp"

#include <algorithm>
#include <stdexcept>

namespace fec_bench {

GFPoly::GFPoly(GaloisField field, std::vector<Symbol> high_first)
    : field_(field), coeffs_(high_first.rbegin(), high_first.rend()) {
  for (Symbol symbol : coeffs_) {
    if (!field_.contains(symbol)) {
      throw std::invalid_argument("coefficient outside the field");
    }
  }
  trim();
}

GFPoly GFPoly::from_ascending(GaloisField field, std::vector<Symbol> low_first) {
  std::reverse(low_first.begin(), low_first.end());
  return GFPoly(field, std::move(low_first));
}

GFPoly GFPoly::from_binary(std::uint64_t mask) {
  std::vector<Symbol> low_first;
  for (; mask != 0; mask >>= 1) {
    low_first.push_back(static_cast<Symbol>(mask & 1u));
  }
  return from_ascending(GaloisField(1), std::move(low_first));
}

GFPoly GFPoly::monomial(GaloisField field, int degree, Symbol coeff) {
  if (degree < 0) {
    throw std::invalid_argument("degree must be non-negative");
  }
  std::vector<Symbol> high_first(static_cast<std::size_t>(degree) + 1, 0);
  high_first.front() = coeff;
  return GFPoly(field, std::move(high_first));
}

GFPoly GFPoly::from_roots(GaloisField field, const std::vector<Symbol>& roots) {
  GFPoly product(field, {1});
  for (Symbol root : roots) {
    product = product * GFPoly(field, {1, root});
  }
  return product;
}

void GFPoly::trim() {
  while (!coeffs_.empty() && coeffs_.back() == 0) {
    coeffs_.pop_back();
  }
}

Symbol GFPoly::eval(Symbol point) const noexcept {  // Horner
  Symbol value = 0;
  for (auto iter = coeffs_.rbegin(); iter != coeffs_.rend(); ++iter) {
    value = GaloisField::add(field_.mul(value, point), *iter);
  }
  return value;
}

GFElement GFPoly::operator()(const GFElement& point) const {
  require_same_field(field_, point.field());
  return {field_, eval(point.value())};
}

GFPoly GFPoly::scaled(Symbol factor) const {
  GFPoly out = *this;
  for (Symbol& symbol : out.coeffs_) {
    symbol = field_.mul(symbol, factor);
  }
  out.trim();
  return out;
}

GFPoly GFPoly::monic() const {
  return is_zero() ? *this : scaled(field_.inv(leading()));
}

GFPoly GFPoly::derivative() const {
  // d/dx c_i x^i = i c_i x^(i-1), and i c_i = c_i for odd i, 0 for even i.
  GFPoly out(field_);
  for (int power = 1; power <= degree(); ++power) {
    out.coeffs_.push_back(power % 2 ? coeff(power) : Symbol{0});
  }
  out.trim();
  return out;
}

GFPoly GFPoly::truncated(int term_count) const {
  GFPoly out = *this;
  if (static_cast<int>(out.coeffs_.size()) > term_count) {
    out.coeffs_.resize(static_cast<std::size_t>(std::max(term_count, 0)));
  }
  out.trim();
  return out;
}

std::pair<GFPoly, GFPoly> GFPoly::divmod(const GFPoly& divisor) const {
  require_same_field(field_, divisor.field_);
  if (divisor.is_zero()) {
    throw std::domain_error("polynomial division by zero");
  }
  GFPoly quotient(field_);
  GFPoly remainder = *this;
  if (degree() < divisor.degree()) {
    return {quotient, remainder};
  }

  quotient.coeffs_.assign(static_cast<std::size_t>(degree() - divisor.degree() + 1), 0);
  const Symbol lead_inv = field_.inv(divisor.leading());
  for (int shift = degree() - divisor.degree(); shift >= 0; --shift) {
    const auto offset = static_cast<std::size_t>(shift);
    const Symbol factor =
        field_.mul(remainder.coeffs_[offset + divisor.coeffs_.size() - 1], lead_inv);
    quotient.coeffs_[offset] = factor;
    if (factor == 0) {
      continue;
    }
    for (std::size_t index = 0; index < divisor.coeffs_.size(); ++index) {
      remainder.coeffs_[offset + index] ^= field_.mul(factor, divisor.coeffs_[index]);
    }
  }
  quotient.trim();
  remainder.trim();
  return {quotient, remainder};
}

GFPoly operator+(const GFPoly& left, const GFPoly& right) {
  require_same_field(left.field_, right.field_);
  GFPoly out = left.coeffs_.size() >= right.coeffs_.size() ? left : right;
  const GFPoly& other = left.coeffs_.size() >= right.coeffs_.size() ? right : left;
  for (std::size_t index = 0; index < other.coeffs_.size(); ++index) {
    out.coeffs_[index] ^= other.coeffs_[index];
  }
  out.trim();
  return out;
}

GFPoly operator*(const GFPoly& left, const GFPoly& right) {
  require_same_field(left.field_, right.field_);
  GFPoly out(left.field_);
  if (left.is_zero() || right.is_zero()) {
    return out;
  }
  out.coeffs_.assign(left.coeffs_.size() + right.coeffs_.size() - 1, 0);
  for (std::size_t left_power = 0; left_power < left.coeffs_.size(); ++left_power) {
    for (std::size_t right_power = 0; right_power < right.coeffs_.size(); ++right_power) {
      out.coeffs_[left_power + right_power] ^=
          left.field_.mul(left.coeffs_[left_power], right.coeffs_[right_power]);
    }
  }
  return out;
}

std::string GFPoly::to_string() const {
  if (is_zero()) {
    return "0";
  }
  std::string text;
  for (int power = degree(); power >= 0; --power) {
    const Symbol symbol = coeff(power);
    if (symbol == 0) {
      continue;
    }
    if (!text.empty()) {
      text += " + ";
    }
    if (symbol != 1 || power == 0) {
      text += std::to_string(symbol);
    }
    if (power > 0) {
      text += power == 1 ? "x" : "x^" + std::to_string(power);
    }
  }
  return text;
}

GFPoly gcd(GFPoly left, GFPoly right) {
  while (!right.is_zero()) {
    GFPoly remainder = left % right;
    left = std::move(right);
    right = std::move(remainder);
  }
  return left.monic();
}

GFPoly minimal_polynomial(const GFElement& beta) {
  const GaloisField& ext = beta.field();
  std::vector<Symbol> conjugates;
  Symbol conjugate = beta.value();
  do {
    conjugates.push_back(conjugate);
    conjugate = ext.mul(conjugate, conjugate);
  } while (conjugate != beta.value());
  // The product has all its coefficients in the prime subfield {0, 1}.
  return GFPoly(GaloisField(1), GFPoly::from_roots(ext, conjugates).coeffs());
}

}  // namespace fec_bench
