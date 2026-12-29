#include "fec_bench/galois_field.hpp"

#include <array>
#include <map>
#include <memory>
#include <mutex>
#include <numeric>
#include <stdexcept>
#include <utility>

namespace fec_bench {

std::uint32_t GaloisField::default_primitive_poly(int m) {
  static constexpr std::array<std::uint32_t, 17> kDefaults = {
      0,     0x3,   0x7,   0xB,    0x13,   0x25,   0x43,   0x89,  0x11D,
      0x211, 0x409, 0x805, 0x1053, 0x201B, 0x4443, 0x8003, 0x1100B};
  if (m < 1 || m > 16) throw std::invalid_argument("GF(2^m) requires 1 <= m <= 16");
  return kDefaults[static_cast<std::size_t>(m)];
}

const GaloisField::Tables* GaloisField::tables_for(int m, std::uint32_t poly) {
  static std::mutex mutex;
  static std::map<std::pair<int, std::uint32_t>, std::unique_ptr<const Tables>> registry;

  const std::lock_guard lock(mutex);
  auto& slot = registry[{m, poly}];
  if (slot) return slot.get();

  const std::uint32_t q = 1u << m;
  auto t = std::make_unique<Tables>();
  t->m = m;
  t->q = q;
  t->poly = poly;
  t->exp.resize(2 * (q - 1));
  t->log.assign(q, 0);

  // Walk 1, a, a^2, ... The polynomial is primitive iff the walk visits all
  // q-1 non-zero elements before returning to 1.
  std::uint32_t x = 1;
  for (std::uint32_t i = 0; i < q - 1; ++i) {
    if (i > 0 && x <= 1) throw std::invalid_argument("polynomial is not primitive");
    t->exp[i] = t->exp[i + q - 1] = static_cast<Symbol>(x);
    t->log[x] = i;
    x <<= 1;
    if (x & q) x ^= poly;
  }
  if (x != 1) throw std::invalid_argument("polynomial is not primitive");
  slot = std::move(t);
  return slot.get();
}

GaloisField::GaloisField(int m, std::uint32_t primitive_poly) : tables_(nullptr) {
  const std::uint32_t fallback = default_primitive_poly(m);  // validates m
  if (primitive_poly == 0) primitive_poly = fallback;
  if ((primitive_poly >> m) != 1)
    throw std::invalid_argument("primitive polynomial must have degree m");
  tables_ = tables_for(m, primitive_poly);
}

Symbol GaloisField::inv(Symbol a) const {
  if (a == 0) throw std::domain_error("zero has no inverse");
  return tables_->exp[tables_->q - 1 - tables_->log[a]];
}

Symbol GaloisField::div(Symbol a, Symbol b) const { return mul(a, inv(b)); }

Symbol GaloisField::pow(Symbol a, std::int64_t e) const {
  if (a == 0) {
    if (e < 0) throw std::domain_error("zero has no inverse");
    return e == 0 ? 1 : 0;
  }
  const std::int64_t group = tables_->q - 1;
  return exp((e % group) * static_cast<std::int64_t>(tables_->log[a]));
}

int GaloisField::log(Symbol a) const {
  if (a == 0) throw std::domain_error("log of zero is undefined");
  return static_cast<int>(tables_->log[a]);
}

Symbol GaloisField::exp(std::int64_t e) const noexcept {
  const std::int64_t group = tables_->q - 1;
  e %= group;
  return tables_->exp[static_cast<std::size_t>(e < 0 ? e + group : e)];
}

GFElement GaloisField::operator()(std::uint32_t value) const { return {*this, value}; }
GFElement GaloisField::alpha() const { return {*this, exp(1)}; }

std::string GaloisField::to_string() const {
  std::string terms;
  for (int i = m(); i >= 0; --i) {
    if (!((primitive_poly() >> i) & 1u)) continue;
    if (!terms.empty()) terms += " + ";
    terms += i == 0 ? "1" : i == 1 ? "x" : "x^" + std::to_string(i);
  }
  return "GF(2^" + std::to_string(m()) + ", " + terms + ")";
}

void require_same_field(const GaloisField& a, const GaloisField& b) {
  if (!(a == b))
    throw std::invalid_argument("operands belong to different fields: " + a.to_string() +
                                " and " + b.to_string());
}

GFElement::GFElement(GaloisField field, std::uint32_t value)
    : field_(field), value_(static_cast<Symbol>(value)) {
  if (!field.contains(value))
    throw std::invalid_argument(std::to_string(value) + " is not an element of " +
                                field.to_string());
}

int GFElement::multiplicative_order() const {
  const int group = static_cast<int>(field_.order()) - 1;
  return group / std::gcd(group, log());
}

GFElement operator+(const GFElement& a, const GFElement& b) {
  require_same_field(a.field_, b.field_);
  return {a.field_, GaloisField::add(a.value_, b.value_)};
}
GFElement operator-(const GFElement& a, const GFElement& b) { return a + b; }
GFElement operator*(const GFElement& a, const GFElement& b) {
  require_same_field(a.field_, b.field_);
  return {a.field_, a.field_.mul(a.value_, b.value_)};
}
GFElement operator/(const GFElement& a, const GFElement& b) {
  require_same_field(a.field_, b.field_);
  return {a.field_, a.field_.div(a.value_, b.value_)};
}

std::string GFElement::to_string() const {
  return std::to_string(value_) + " in GF(2^" + std::to_string(field_.m()) + ")";
}

}  // namespace fec_bench
