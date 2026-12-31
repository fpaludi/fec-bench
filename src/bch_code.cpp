#include "fec_bench/bch_code.hpp"

#include <algorithm>
#include <set>
#include <stdexcept>

namespace fec_bench {

namespace {

/// Smallest M such that n divides 2^M - 1.
int locator_degree(int codeword_length) {
  if (codeword_length < 3 || codeword_length % 2 == 0) {
    throw std::invalid_argument("binary BCH codes need an odd codeword_length >= 3");
  }
  std::int64_t power = 1;
  for (int degree = 1; degree <= 16; ++degree) {
    power = power * 2 % codeword_length;
    if (power == 1) {
      return degree;
    }
  }
  throw std::invalid_argument("codeword_length=" + std::to_string(codeword_length) +
                              " needs a locator field above GF(2^16)");
}

int distance_for(int codeword_length, int correctable_errors) {
  if (correctable_errors < 1 || correctable_errors > (codeword_length - 1) / 2) {
    throw std::invalid_argument("BCH codes need 1 <= correctable_errors < codeword_length / 2");
  }
  return 2 * correctable_errors + 1;
}

}  // namespace

BCHCode::BCHCode(int codeword_length, const GFPoly& generator, GaloisField locator, int first_root,
                 int distance)
    : CyclicCode(codeword_length, generator),
      locator_(locator),
      first_root_(first_root),
      distance_(distance),
      step_((static_cast<std::int64_t>(locator.order()) - 1) / codeword_length) {}

BCHCode::BCHCode(int codeword_length, int correctable_errors, std::uint32_t primitive_poly,
                 int first_root)
    : BCHCode(codeword_length,
              make_generator(
                  GaloisField(1), GaloisField(locator_degree(codeword_length), primitive_poly),
                  codeword_length, first_root, distance_for(codeword_length, correctable_errors)),
              GaloisField(locator_degree(codeword_length), primitive_poly), first_root,
              distance_for(codeword_length, correctable_errors)) {}

GFPoly BCHCode::make_generator(const GaloisField& symbols, const GaloisField& locator,
                               int codeword_length, int first_root, int distance) {
  const std::int64_t group = static_cast<std::int64_t>(locator.order()) - 1;
  if (codeword_length < 1 || group % codeword_length) {
    throw std::invalid_argument("codeword_length must divide 2^degree - 1 of the locator field");
  }
  if (distance < 2 || distance > codeword_length + 1) {
    throw std::invalid_argument("designed distance out of range");
  }
  const std::int64_t step = group / codeword_length;
  const bool same_field = symbols == locator;
  if (!same_field && symbols.degree() != 1) {
    throw std::invalid_argument("the symbol field must be GF(2) or the locator field");
  }

  GFPoly generator(symbols, {1});
  std::set<Symbol> covered;  // roots already in g(x)
  for (int index = 0; index < distance - 1; ++index) {
    const Symbol root = locator.exp((static_cast<std::int64_t>(first_root) + index) * step);
    if (!covered.insert(root).second) {
      continue;
    }
    if (same_field) {
      generator = generator * GFPoly(symbols, {1, root});
      continue;
    }
    for (Symbol conjugate = locator.mul(root, root); conjugate != root;
         conjugate = locator.mul(conjugate, conjugate)) {
      covered.insert(conjugate);
    }
    generator = generator * minimal_polynomial(locator(root));
  }
  if (generator.degree() >= codeword_length) {
    throw std::invalid_argument("no information symbols left: correctable_errors is too large");
  }
  return generator;
}

std::shared_ptr<BCHCode> BCHCode::from_generator_poly(int codeword_length, const GFPoly& generator,
                                                      std::uint32_t primitive_poly) {
  if (generator.field().degree() != 1) {
    throw std::invalid_argument("expected a polynomial over GF(2)");
  }
  const GaloisField locator(locator_degree(codeword_length), primitive_poly);
  const std::int64_t step = (static_cast<std::int64_t>(locator.order()) - 1) / codeword_length;
  const GFPoly lifted(locator, generator.coeffs());

  std::vector<bool> is_root(static_cast<std::size_t>(codeword_length));
  for (int index = 0; index < codeword_length; ++index) {
    is_root[static_cast<std::size_t>(index)] = lifted.eval(locator.exp(index * step)) == 0;
  }
  // Longest cyclic run of roots; ties prefer the narrow-sense start at 1.
  int best_start = 1;
  int best_run = 0;
  for (int offset = 0; offset < codeword_length; ++offset) {
    const int start = (1 + offset) % codeword_length;
    int run = 0;
    while (run < codeword_length &&
           is_root[static_cast<std::size_t>((start + run) % codeword_length)]) {
      ++run;
    }
    if (run > best_run) {
      best_run = run;
      best_start = start;
    }
  }
  if (best_run == 0) {
    throw std::invalid_argument(
        "the generator polynomial has no codeword_length-th root of unity as a root");
  }
  return std::shared_ptr<BCHCode>(
      new BCHCode(codeword_length, generator, locator, best_start, best_run + 1));
}

std::string BCHCode::name() const {
  return "BCH(" + std::to_string(codeword_length()) + "," + std::to_string(message_length()) +
         ",t=" + std::to_string(correctable_errors()) + ")";
}

std::vector<Symbol> BCHCode::power_sums(std::span<const Symbol> received) const {
  std::vector<Symbol> points(static_cast<std::size_t>(distance_ - 1));
  for (std::size_t index = 0; index < points.size(); ++index) {
    points[index] = beta_pow(first_root_ + static_cast<std::int64_t>(index));
  }
  // Horner at every point at once, which is much faster than one point after another.
  std::vector<Symbol> sums(points.size(), 0);
  for (Symbol symbol : received) {
    for (std::size_t index = 0; index < sums.size(); ++index) {
      sums[index] = locator_.mul(sums[index], points[index]) ^ symbol;
    }
  }
  return sums;
}

std::pair<GFPoly, int> BCHCode::berlekamp_massey(const GaloisField& field,
                                                 std::span<const Symbol> syndromes) {
  // lambda and previous hold coefficients in ascending order.
  std::vector<Symbol> lambda(syndromes.size() + 1, 0);
  std::vector<Symbol> previous(syndromes.size() + 1, 0);
  lambda[0] = previous[0] = 1;
  int register_length = 0;
  std::size_t gap = 1;  // steps since `previous` was saved
  Symbol previous_discrepancy = 1;

  for (std::size_t step = 0; step < syndromes.size(); ++step) {
    Symbol discrepancy = syndromes[step];
    for (std::size_t index = 1; index <= static_cast<std::size_t>(register_length); ++index) {
      discrepancy ^= field.mul(lambda[index], syndromes[step - index]);
    }
    if (discrepancy == 0) {
      ++gap;
      continue;
    }
    // lambda(x) -= (discrepancy / previous_discrepancy) x^gap previous(x)
    const Symbol scale = field.div(discrepancy, previous_discrepancy);
    std::vector<Symbol> updated = lambda;
    for (std::size_t index = gap; index < updated.size(); ++index) {
      updated[index] ^= field.mul(scale, previous[index - gap]);
    }
    if (2 * static_cast<std::size_t>(register_length) <= step) {
      register_length = static_cast<int>(step) + 1 - register_length;
      previous = std::move(lambda);
      previous_discrepancy = discrepancy;
      gap = 1;
    } else {
      ++gap;
    }
    lambda = std::move(updated);
  }
  return {GFPoly::from_ascending(field, std::move(lambda)), register_length};
}

std::vector<int> BCHCode::chien_search(const GFPoly& lambda) const {
  const auto terms = static_cast<std::size_t>(lambda.degree() + 1);
  std::vector<Symbol> term(terms);
  std::vector<Symbol> factor(terms);
  for (std::size_t index = 0; index < terms; ++index) {
    term[index] = lambda.coeff(static_cast<int>(index));
    factor[index] = beta_pow(-static_cast<std::int64_t>(index));
  }
  std::vector<int> degrees;
  for (int degree = 0;
       degree < codeword_length() && static_cast<int>(degrees.size()) < lambda.degree(); ++degree) {
    Symbol sum = 0;  // Lambda(beta^-degree)
    for (std::size_t index = 0; index < terms; ++index) {
      sum ^= term[index];
      term[index] = locator_.mul(term[index], factor[index]);
    }
    if (sum == 0) {
      degrees.push_back(degree);
    }
  }
  return degrees;
}

std::vector<Symbol> BCHCode::error_values(std::span<const Symbol>, const GFPoly&,
                                          const std::vector<int>& degrees) const {
  return std::vector<Symbol>(degrees.size(), 1);
}

DecodeResult BCHCode::decode(std::span<const Symbol> received) const {
  check_word(received, codeword_length(), "received word");
  const auto syndromes = power_sums(received);
  std::vector<Symbol> word(received.begin(), received.end());
  const auto all_zero = [](const std::vector<Symbol>& symbols) {
    return std::all_of(symbols.begin(), symbols.end(), [](Symbol symbol) { return symbol == 0; });
  };
  // g(x) can have roots outside the consecutive ones, which the syndromes S_j do not see.
  // Only the parity-check matrix tells whether the word is a codeword.
  const auto accept_codeword = [&](int corrected) {
    DecodeResult result = make_result(std::move(word), corrected, true);
    return all_zero(result.syndrome) ? result : failure(received);
  };
  if (all_zero(syndromes)) {
    return accept_codeword(0);
  }

  const auto [lambda, error_count] = berlekamp_massey(locator_, syndromes);
  if (error_count > correctable_errors() || lambda.degree() != error_count) {
    return failure(received);
  }
  const auto degrees = chien_search(lambda);
  if (static_cast<int>(degrees.size()) != error_count) {
    return failure(received);
  }
  const auto values = error_values(syndromes, lambda, degrees);

  // The error pattern must reproduce every syndrome: S_j = sum_l e_l X_l^(b+j).
  for (std::size_t index = 0; index < syndromes.size(); ++index) {
    Symbol sum = 0;
    for (std::size_t error = 0; error < degrees.size(); ++error) {
      sum ^=
          locator_.mul(values[error], beta_pow(static_cast<std::int64_t>(degrees[error]) *
                                               (first_root_ + static_cast<std::int64_t>(index))));
    }
    if (sum != syndromes[index]) {
      return failure(received);
    }
  }

  for (std::size_t error = 0; error < degrees.size(); ++error) {
    word[static_cast<std::size_t>(codeword_length() - 1 - degrees[error])] ^= values[error];
  }
  return accept_codeword(error_count);
}

}  // namespace fec_bench
