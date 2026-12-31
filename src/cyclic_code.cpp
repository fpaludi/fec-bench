#include "fec_bench/cyclic_code.hpp"

#include <algorithm>
#include <stdexcept>

namespace fec_bench {

GFPoly cyclic_check_poly(int codeword_length, const GFPoly& generator) {
  if (codeword_length < 1) {
    throw std::invalid_argument("codeword_length must be positive");
  }
  if (generator.is_zero()) {
    throw std::invalid_argument("the generator polynomial is zero");
  }
  const GaloisField& field = generator.field();
  const auto [check_poly, remainder] =
      (GFPoly::monomial(field, codeword_length) + GFPoly(field, {1})).divmod(generator.monic());
  if (!remainder.is_zero()) {
    throw std::invalid_argument("g(x) does not divide x^" + std::to_string(codeword_length) +
                                " - 1");
  }
  return check_poly;
}

CyclicCode::CyclicCode(int codeword_length, const GFPoly& generator)
    : LinearBlockCode(generator.field(), codeword_length, codeword_length - generator.degree()),
      generator_poly_(generator.monic()),
      check_poly_(cyclic_check_poly(codeword_length, generator)) {}

std::string CyclicCode::name() const {
  return "Cyclic(" + std::to_string(codeword_length()) + "," + std::to_string(message_length()) +
         ")";
}

std::vector<Symbol> CyclicCode::encode(std::span<const Symbol> message) const {
  check_word(message, message_length(), "message");
  const auto parity_count = static_cast<std::size_t>(codeword_length() - message_length());
  std::vector<Symbol> word(message.begin(), message.end());
  if (parity_count == 0) {
    return word;
  }

  // Division register: reg[0] holds the highest degree, parity_count - 1.
  std::vector<Symbol> low_coeffs(parity_count);
  std::vector<Symbol> reg(parity_count, 0);
  for (std::size_t index = 0; index < parity_count; ++index) {
    low_coeffs[index] = generator_poly_.coeff(static_cast<int>(parity_count - 1 - index));
  }
  for (Symbol symbol : message) {
    const Symbol feedback = symbol ^ reg[0];
    std::shift_left(reg.begin(), reg.end(), 1);
    reg[parity_count - 1] = 0;
    if (feedback == 0) {
      continue;
    }
    for (std::size_t index = 0; index < parity_count; ++index) {
      reg[index] ^= field().mul(feedback, low_coeffs[index]);
    }
  }
  word.insert(word.end(), reg.begin(), reg.end());
  return word;
}

GFMatrix CyclicCode::generator_matrix_from_poly(int codeword_length, const GFPoly& generator,
                                                bool systematic) {
  cyclic_check_poly(codeword_length, generator);  // validates
  const GFPoly monic = generator.monic();
  const GaloisField& field = monic.field();
  const int parity_count = monic.degree();
  const int message_length = codeword_length - parity_count;
  GFMatrix out(field, static_cast<std::size_t>(message_length),
               static_cast<std::size_t>(codeword_length));
  // The column of a degree is codeword_length - 1 - degree.
  if (!systematic) {
    for (int row = 0; row < message_length; ++row) {  // this row is x^(k-1-row) g(x)
      for (int degree = 0; degree <= parity_count; ++degree) {
        out(static_cast<std::size_t>(row),
            static_cast<std::size_t>(codeword_length - 1 - (message_length - 1 - row + degree))) =
            monic.coeff(degree);
      }
    }
    return out;
  }
  // From the last row up, the parity of a row is x^(n-1-row) mod g(x).
  GFPoly remainder = GFPoly::monomial(field, parity_count) % monic;
  for (int row = message_length - 1; row >= 0; --row) {
    out(static_cast<std::size_t>(row), static_cast<std::size_t>(row)) = 1;
    for (int degree = 0; degree < parity_count; ++degree) {
      out(static_cast<std::size_t>(row), static_cast<std::size_t>(codeword_length - 1 - degree)) =
          remainder.coeff(degree);
    }
    remainder = (remainder * GFPoly::monomial(field, 1)) % monic;
  }
  return out;
}

GFMatrix CyclicCode::parity_check_matrix_from_poly(int codeword_length, const GFPoly& generator,
                                                   bool systematic) {
  const GFPoly check_poly = cyclic_check_poly(codeword_length, generator);
  const int parity_count = generator.degree();
  const int message_length = codeword_length - parity_count;
  GFMatrix out(generator.field(), static_cast<std::size_t>(parity_count),
               static_cast<std::size_t>(codeword_length));
  if (!systematic) {
    // c(x) h(x) = 0 mod x^n - 1, so sum_i c_i h_(j-i) = 0 for j = k..n-1.
    for (int row = 0; row < parity_count; ++row) {
      const int top_degree = codeword_length - 1 - row;
      for (int degree = top_degree - message_length; degree <= top_degree; ++degree) {
        out(static_cast<std::size_t>(row), static_cast<std::size_t>(codeword_length - 1 - degree)) =
            check_poly.coeff(top_degree - degree);
      }
    }
    return out;
  }
  const GFMatrix systematic_generator =
      generator_matrix_from_poly(codeword_length, generator, true);
  for (int row = 0; row < parity_count; ++row) {
    const auto out_row = static_cast<std::size_t>(row);
    const auto message_count = static_cast<std::size_t>(message_length);
    for (std::size_t col = 0; col < message_count; ++col) {
      out(out_row, col) = systematic_generator(col, message_count + out_row);
    }
    out(out_row, message_count + out_row) = 1;
  }
  return out;
}

GFMatrix CyclicCode::build_generator_matrix() const {
  return generator_matrix_from_poly(codeword_length(), generator_poly_);
}

GFMatrix CyclicCode::build_parity_check_matrix() const {
  return parity_check_matrix_from_poly(codeword_length(), generator_poly_);
}

}  // namespace fec_bench
