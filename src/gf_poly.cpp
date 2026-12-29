#include "fec_bench/gf_poly.hpp"

#include <algorithm>
#include <stdexcept>

namespace fec_bench {

GFPoly::GFPoly(GaloisField field, std::vector<Symbol> high_first)
    : field_(field), c_(high_first.rbegin(), high_first.rend()) {
  for (Symbol s : c_)
    if (!field_.contains(s)) throw std::invalid_argument("coefficient outside the field");
  trim();
}

GFPoly GFPoly::from_ascending(GaloisField field, std::vector<Symbol> low_first) {
  std::reverse(low_first.begin(), low_first.end());
  return GFPoly(field, std::move(low_first));
}

GFPoly GFPoly::from_binary(std::uint64_t mask) {
  std::vector<Symbol> low_first;
  for (; mask != 0; mask >>= 1) low_first.push_back(static_cast<Symbol>(mask & 1u));
  return from_ascending(GaloisField(1), std::move(low_first));
}

GFPoly GFPoly::monomial(GaloisField field, int degree, Symbol coeff) {
  if (degree < 0) throw std::invalid_argument("degree must be non-negative");
  std::vector<Symbol> high_first(static_cast<std::size_t>(degree) + 1, 0);
  high_first.front() = coeff;
  return GFPoly(field, std::move(high_first));
}

GFPoly GFPoly::from_roots(GaloisField field, const std::vector<Symbol>& roots) {
  GFPoly p(field, {1});
  for (Symbol r : roots) p = p * GFPoly(field, {1, r});
  return p;
}

void GFPoly::trim() {
  while (!c_.empty() && c_.back() == 0) c_.pop_back();
}

Symbol GFPoly::eval(Symbol x) const noexcept {  // Horner
  Symbol y = 0;
  for (auto it = c_.rbegin(); it != c_.rend(); ++it)
    y = GaloisField::add(field_.mul(y, x), *it);
  return y;
}

GFElement GFPoly::operator()(const GFElement& x) const {
  require_same_field(field_, x.field());
  return {field_, eval(x.value())};
}

GFPoly GFPoly::scaled(Symbol s) const {
  GFPoly out = *this;
  for (Symbol& c : out.c_) c = field_.mul(c, s);
  out.trim();
  return out;
}

GFPoly GFPoly::monic() const { return is_zero() ? *this : scaled(field_.inv(leading())); }

GFPoly GFPoly::derivative() const {
  // d/dx c_i x^i = i c_i x^(i-1), and i c_i = c_i for odd i, 0 for even i.
  GFPoly out(field_);
  for (int i = 1; i <= degree(); ++i) out.c_.push_back(i % 2 ? coeff(i) : Symbol{0});
  out.trim();
  return out;
}

GFPoly GFPoly::truncated(int n) const {
  GFPoly out = *this;
  if (static_cast<int>(out.c_.size()) > n) out.c_.resize(static_cast<std::size_t>(std::max(n, 0)));
  out.trim();
  return out;
}

std::pair<GFPoly, GFPoly> GFPoly::divmod(const GFPoly& d) const {
  require_same_field(field_, d.field_);
  if (d.is_zero()) throw std::domain_error("polynomial division by zero");
  GFPoly quotient(field_), rem = *this;
  if (degree() < d.degree()) return {quotient, rem};

  quotient.c_.assign(static_cast<std::size_t>(degree() - d.degree() + 1), 0);
  const Symbol lead_inv = field_.inv(d.leading());
  for (int shift = degree() - d.degree(); shift >= 0; --shift) {
    const auto s = static_cast<std::size_t>(shift);
    const Symbol f = field_.mul(rem.c_[s + d.c_.size() - 1], lead_inv);
    quotient.c_[s] = f;
    if (f == 0) continue;
    for (std::size_t i = 0; i < d.c_.size(); ++i) rem.c_[s + i] ^= field_.mul(f, d.c_[i]);
  }
  quotient.trim();
  rem.trim();
  return {quotient, rem};
}

GFPoly operator+(const GFPoly& a, const GFPoly& b) {
  require_same_field(a.field_, b.field_);
  GFPoly out = a.c_.size() >= b.c_.size() ? a : b;
  const GFPoly& other = a.c_.size() >= b.c_.size() ? b : a;
  for (std::size_t i = 0; i < other.c_.size(); ++i) out.c_[i] ^= other.c_[i];
  out.trim();
  return out;
}

GFPoly operator*(const GFPoly& a, const GFPoly& b) {
  require_same_field(a.field_, b.field_);
  GFPoly out(a.field_);
  if (a.is_zero() || b.is_zero()) return out;
  out.c_.assign(a.c_.size() + b.c_.size() - 1, 0);
  for (std::size_t i = 0; i < a.c_.size(); ++i)
    for (std::size_t j = 0; j < b.c_.size(); ++j)
      out.c_[i + j] ^= a.field_.mul(a.c_[i], b.c_[j]);
  return out;
}

std::string GFPoly::to_string() const {
  if (is_zero()) return "0";
  std::string s;
  for (int i = degree(); i >= 0; --i) {
    const Symbol c = coeff(i);
    if (c == 0) continue;
    if (!s.empty()) s += " + ";
    if (c != 1 || i == 0) s += std::to_string(c);
    if (i > 0) s += i == 1 ? "x" : "x^" + std::to_string(i);
  }
  return s;
}

GFPoly gcd(GFPoly a, GFPoly b) {
  while (!b.is_zero()) {
    GFPoly r = a % b;
    a = std::move(b);
    b = std::move(r);
  }
  return a.monic();
}

GFPoly minimal_polynomial(const GFElement& beta) {
  const GaloisField& ext = beta.field();
  std::vector<Symbol> conjugates;
  Symbol c = beta.value();
  do {
    conjugates.push_back(c);
    c = ext.mul(c, c);
  } while (c != beta.value());
  // The product has all its coefficients in the prime subfield {0, 1}.
  return GFPoly(GaloisField(1), GFPoly::from_roots(ext, conjugates).coeffs());
}

}  // namespace fec_bench
