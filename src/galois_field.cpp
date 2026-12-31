#include "fec_bench/galois_field.hpp"

#include <array>
#include <map>
#include <memory>
#include <mutex>
#include <numeric>
#include <stdexcept>
#include <utility>

namespace fec_bench {

std::uint32_t GaloisField::default_primitive_poly(int degree) {
  static constexpr std::array<std::uint32_t, 17> kDefaults = {
      0,     0x3,   0x7,   0xB,    0x13,   0x25,   0x43,   0x89,   0x11D,
      0x211, 0x409, 0x805, 0x1053, 0x201B, 0x4443, 0x8003, 0x1100B};
  if (degree < 1 || degree > 16) {
    throw std::invalid_argument("the field degree must be between 1 and 16");
  }
  return kDefaults[static_cast<std::size_t>(degree)];
}

const GaloisField::Tables* GaloisField::tables_for(int degree, std::uint32_t poly) {
  static std::mutex mutex;
  static std::map<std::pair<int, std::uint32_t>, std::unique_ptr<const Tables>> registry;

  const std::lock_guard lock(mutex);
  auto& slot = registry[{degree, poly}];
  if (slot) {
    return slot.get();
  }

  const std::uint32_t order = 1u << degree;
  auto tables = std::make_unique<Tables>();
  tables->degree = degree;
  tables->order = order;
  tables->poly = poly;
  tables->exp.assign(4 * (order - 1) + 1, 0);
  tables->log.assign(order, 2 * (order - 1));

  // Walk 1, a, a^2, ... The polynomial is primitive iff the walk visits all
  // q-1 non-zero elements before returning to 1.
  std::uint32_t element = 1;
  for (std::uint32_t power = 0; power < order - 1; ++power) {
    if (power > 0 && element <= 1) {
      throw std::invalid_argument("polynomial is not primitive");
    }
    tables->exp[power] = tables->exp[power + order - 1] = static_cast<Symbol>(element);
    tables->log[element] = power;
    element <<= 1;
    if (element & order) {
      element ^= poly;
    }
  }
  if (element != 1) {
    throw std::invalid_argument("polynomial is not primitive");
  }
  slot = std::move(tables);
  return slot.get();
}

GaloisField::GaloisField(int degree, std::uint32_t primitive_poly) : tables_(nullptr) {
  const std::uint32_t fallback = default_primitive_poly(degree);  // validates the degree
  if (primitive_poly == 0) {
    primitive_poly = fallback;
  }
  if ((primitive_poly >> degree) != 1) {
    throw std::invalid_argument("primitive polynomial must have the degree of the field");
  }
  tables_ = tables_for(degree, primitive_poly);
}

Symbol GaloisField::inv(Symbol value) const {
  if (value == 0) {
    throw std::domain_error("zero has no inverse");
  }
  return tables_->exp[tables_->order - 1 - tables_->log[value]];
}

Symbol GaloisField::div(Symbol dividend, Symbol divisor) const {
  return mul(dividend, inv(divisor));
}

Symbol GaloisField::pow(Symbol base, std::int64_t exponent) const {
  if (base == 0) {
    if (exponent < 0) {
      throw std::domain_error("zero has no inverse");
    }
    return exponent == 0 ? 1 : 0;
  }
  const std::int64_t group = tables_->order - 1;
  return exp((exponent % group) * static_cast<std::int64_t>(tables_->log[base]));
}

int GaloisField::log(Symbol value) const {
  if (value == 0) {
    throw std::domain_error("log of zero is undefined");
  }
  return static_cast<int>(tables_->log[value]);
}

Symbol GaloisField::exp(std::int64_t exponent) const noexcept {
  const std::int64_t group = tables_->order - 1;
  exponent %= group;
  return tables_->exp[static_cast<std::size_t>(exponent < 0 ? exponent + group : exponent)];
}

GFElement GaloisField::operator()(std::uint32_t value) const {
  return {*this, value};
}

GFElement GaloisField::alpha() const {
  return {*this, exp(1)};
}

std::string GaloisField::to_string() const {
  std::string terms;
  for (int power = degree(); power >= 0; --power) {
    if (!((primitive_poly() >> power) & 1u)) {
      continue;
    }
    if (!terms.empty()) {
      terms += " + ";
    }
    terms += power == 0 ? "1" : power == 1 ? "x" : "x^" + std::to_string(power);
  }
  return "GF(2^" + std::to_string(degree()) + ", " + terms + ")";
}

void require_same_field(const GaloisField& left, const GaloisField& right) {
  if (!(left == right)) {
    throw std::invalid_argument("operands belong to different fields: " + left.to_string() +
                                " and " + right.to_string());
  }
}

GFElement::GFElement(GaloisField field, std::uint32_t value)
    : field_(field), value_(static_cast<Symbol>(value)) {
  if (!field.contains(value)) {
    throw std::invalid_argument(std::to_string(value) + " is not an element of " +
                                field.to_string());
  }
}

int GFElement::multiplicative_order() const {
  const int group = static_cast<int>(field_.order()) - 1;
  return group / std::gcd(group, log());
}

GFElement operator+(const GFElement& left, const GFElement& right) {
  require_same_field(left.field_, right.field_);
  return {left.field_, GaloisField::add(left.value_, right.value_)};
}

GFElement operator-(const GFElement& left, const GFElement& right) {
  return left + right;
}

GFElement operator*(const GFElement& left, const GFElement& right) {
  require_same_field(left.field_, right.field_);
  return {left.field_, left.field_.mul(left.value_, right.value_)};
}

GFElement operator/(const GFElement& left, const GFElement& right) {
  require_same_field(left.field_, right.field_);
  return {left.field_, left.field_.div(left.value_, right.value_)};
}

std::string GFElement::to_string() const {
  return std::to_string(value_) + " in GF(2^" + std::to_string(field_.degree()) + ")";
}

}  // namespace fec_bench
