#include "fec_bench/bch_code.hpp"

#include <algorithm>
#include <set>
#include <stdexcept>

namespace fec_bench {

namespace {

/// Smallest M such that n divides 2^M - 1.
int locator_degree(int n) {
  if (n < 3 || n % 2 == 0) throw std::invalid_argument("binary BCH codes need an odd n >= 3");
  std::int64_t power = 1;
  for (int m = 1; m <= 16; ++m) {
    power = power * 2 % n;
    if (power == 1) return m;
  }
  throw std::invalid_argument("n=" + std::to_string(n) + " needs a locator field above GF(2^16)");
}

int distance_for(int n, int t) {
  if (t < 1 || 2 * t >= n) throw std::invalid_argument("BCH codes need 1 <= t < n/2");
  return 2 * t + 1;
}

}  // namespace

BCHCode::BCHCode(int n, const GFPoly& g, GaloisField locator, int b, int delta)
    : CyclicCode(n, g),
      locator_(locator),
      b_(b),
      delta_(delta),
      step_((static_cast<std::int64_t>(locator.order()) - 1) / n) {}

BCHCode::BCHCode(int n, int t, std::uint32_t primitive_poly, int b)
    : BCHCode(n,
              make_generator(GaloisField(1), GaloisField(locator_degree(n), primitive_poly), n, b,
                             distance_for(n, t)),
              GaloisField(locator_degree(n), primitive_poly), b, distance_for(n, t)) {}

GFPoly BCHCode::make_generator(const GaloisField& symbols, const GaloisField& locator, int n, int b,
                               int delta) {
  const std::int64_t group = static_cast<std::int64_t>(locator.order()) - 1;
  if (n < 1 || group % n) throw std::invalid_argument("n must divide 2^m - 1 of the locator field");
  if (delta < 2 || delta > n + 1) throw std::invalid_argument("designed distance out of range");
  const std::int64_t step = group / n;
  const bool same_field = symbols == locator;
  if (!same_field && symbols.m() != 1)
    throw std::invalid_argument("the symbol field must be GF(2) or the locator field");

  GFPoly g(symbols, {1});
  std::set<Symbol> covered;  // roots already in g
  for (int j = 0; j < delta - 1; ++j) {
    const Symbol root = locator.exp((static_cast<std::int64_t>(b) + j) * step);
    if (!covered.insert(root).second) continue;
    if (same_field) {
      g = g * GFPoly(symbols, {1, root});
      continue;
    }
    for (Symbol c = locator.mul(root, root); c != root; c = locator.mul(c, c)) covered.insert(c);
    g = g * minimal_polynomial(locator(root));
  }
  if (g.degree() >= n) throw std::invalid_argument("no information symbols left: t is too large");
  return g;
}

std::shared_ptr<BCHCode> BCHCode::from_generator_poly(int n, const GFPoly& g,
                                                      std::uint32_t primitive_poly) {
  if (g.field().m() != 1) throw std::invalid_argument("expected a polynomial over GF(2)");
  const GaloisField locator(locator_degree(n), primitive_poly);
  const std::int64_t step = (static_cast<std::int64_t>(locator.order()) - 1) / n;
  const GFPoly lifted(locator, g.coeffs());

  std::vector<bool> is_root(static_cast<std::size_t>(n));
  for (int i = 0; i < n; ++i) is_root[static_cast<std::size_t>(i)] = lifted.eval(locator.exp(i * step)) == 0;
  // Longest cyclic run of roots; ties prefer the narrow-sense start b = 1.
  int best_start = 1, best_run = 0;
  for (int offset = 0; offset < n; ++offset) {
    const int start = (1 + offset) % n;
    int run = 0;
    while (run < n && is_root[static_cast<std::size_t>((start + run) % n)]) ++run;
    if (run > best_run) best_run = run, best_start = start;
  }
  if (best_run == 0) throw std::invalid_argument("g(x) has no n-th root of unity as a root");
  return std::shared_ptr<BCHCode>(new BCHCode(n, g, locator, best_start, best_run + 1));
}

std::string BCHCode::name() const {
  return "BCH(" + std::to_string(n()) + "," + std::to_string(k()) + ",t=" + std::to_string(t()) + ")";
}

std::vector<Symbol> BCHCode::power_sums(std::span<const Symbol> received) const {
  std::vector<Symbol> s(static_cast<std::size_t>(delta_ - 1));
  for (std::size_t j = 0; j < s.size(); ++j) {
    const Symbol x = beta_pow(b_ + static_cast<std::int64_t>(j));
    Symbol y = 0;
    for (Symbol r : received) y = locator_.mul(y, x) ^ r;  // Horner
    s[j] = y;
  }
  return s;
}

std::pair<GFPoly, int> BCHCode::berlekamp_massey(const GaloisField& gf, std::span<const Symbol> s) {
  // lambda and previous hold coefficients in ascending order.
  std::vector<Symbol> lambda(s.size() + 1, 0), previous(s.size() + 1, 0);
  lambda[0] = previous[0] = 1;
  int length = 0;
  std::size_t gap = 1;                 // steps since `previous` was saved
  Symbol previous_discrepancy = 1;

  for (std::size_t i = 0; i < s.size(); ++i) {
    Symbol d = s[i];
    for (std::size_t j = 1; j <= static_cast<std::size_t>(length); ++j) d ^= gf.mul(lambda[j], s[i - j]);
    if (d == 0) {
      ++gap;
      continue;
    }
    // lambda(x) -= (d / previous_d) x^gap previous(x)
    const Symbol scale = gf.div(d, previous_discrepancy);
    std::vector<Symbol> updated = lambda;
    for (std::size_t j = gap; j < updated.size(); ++j) updated[j] ^= gf.mul(scale, previous[j - gap]);
    if (2 * static_cast<std::size_t>(length) <= i) {
      length = static_cast<int>(i) + 1 - length;
      previous = std::move(lambda);
      previous_discrepancy = d;
      gap = 1;
    } else {
      ++gap;
    }
    lambda = std::move(updated);
  }
  return {GFPoly::from_ascending(gf, std::move(lambda)), length};
}

std::vector<int> BCHCode::chien_search(const GFPoly& lambda) const {
  const auto terms = static_cast<std::size_t>(lambda.degree() + 1);
  std::vector<Symbol> term(terms), factor(terms);
  for (std::size_t j = 0; j < terms; ++j) {
    term[j] = lambda.coeff(static_cast<int>(j));
    factor[j] = beta_pow(-static_cast<std::int64_t>(j));
  }
  std::vector<int> degrees;
  for (int i = 0; i < n() && static_cast<int>(degrees.size()) < lambda.degree(); ++i) {
    Symbol sum = 0;  // Lambda(beta^-i)
    for (std::size_t j = 0; j < terms; ++j) {
      sum ^= term[j];
      term[j] = locator_.mul(term[j], factor[j]);
    }
    if (sum == 0) degrees.push_back(i);
  }
  return degrees;
}

std::vector<Symbol> BCHCode::error_values(std::span<const Symbol>, const GFPoly&,
                                          const std::vector<int>& degrees) const {
  return std::vector<Symbol>(degrees.size(), 1);
}

DecodeResult BCHCode::decode(std::span<const Symbol> received) const {
  check_word(received, n(), "received word");
  const auto s = power_sums(received);
  std::vector<Symbol> word(received.begin(), received.end());
  if (std::all_of(s.begin(), s.end(), [](Symbol x) { return x == 0; }))
    return {extract_message(word), std::move(word), 0, true};

  const auto [lambda, length] = berlekamp_massey(locator_, s);
  if (length > t() || lambda.degree() != length) return failure(received);
  const auto degrees = chien_search(lambda);
  if (static_cast<int>(degrees.size()) != length) return failure(received);
  const auto values = error_values(s, lambda, degrees);

  // The error pattern must reproduce every syndrome: S_j = sum_l e_l X_l^(b+j).
  for (std::size_t j = 0; j < s.size(); ++j) {
    Symbol sum = 0;
    for (std::size_t l = 0; l < degrees.size(); ++l)
      sum ^= locator_.mul(values[l], beta_pow(static_cast<std::int64_t>(degrees[l]) *
                                              (b_ + static_cast<std::int64_t>(j))));
    if (sum != s[j]) return failure(received);
  }

  for (std::size_t l = 0; l < degrees.size(); ++l)
    word[static_cast<std::size_t>(n() - 1 - degrees[l])] ^= values[l];
  auto message = extract_message(word);
  return {std::move(message), std::move(word), length, true};
}

}  // namespace fec_bench
