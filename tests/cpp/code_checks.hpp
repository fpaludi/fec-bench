#pragma once

#include <algorithm>
#include <catch2/catch_test_macros.hpp>
#include <random>
#include <vector>

#include "fec_bench/linear_block_code.hpp"

namespace code_checks {

using namespace fec_bench;
using Word = std::vector<Symbol>;

inline std::mt19937 rng(7);

inline Word random_word(int length, std::uint32_t q) {
  Word w(static_cast<std::size_t>(length));
  for (Symbol& s : w) s = static_cast<Symbol>(rng() % q);
  return w;
}

inline Word with_errors(Word word, int count, std::uint32_t q) {
  std::vector<std::size_t> positions(word.size());
  for (std::size_t i = 0; i < positions.size(); ++i) positions[i] = i;
  std::shuffle(positions.begin(), positions.end(), rng);
  for (int i = 0; i < count; ++i)
    word[positions[static_cast<std::size_t>(i)]] ^= static_cast<Symbol>(1 + rng() % (q - 1));
  return word;
}

/// What every linear code must satisfy.
inline void check_code(const LinearBlockCode& code, int trials = 100) {
  INFO(code.name());
  const std::uint32_t q = code.field().order();
  const GFMatrix &g = code.generator_matrix(), &h = code.parity_check_matrix();
  REQUIRE(g.rows() == static_cast<std::size_t>(code.k()));
  REQUIRE(g.cols() == static_cast<std::size_t>(code.n()));
  REQUIRE(h.rows() == static_cast<std::size_t>(code.n() - code.k()));
  REQUIRE((g * h.transpose()).is_zero());
  for (int trial = 0; trial < trials; ++trial) {
    const Word message = random_word(code.k(), q);
    const Word word = code.encode(message);
    REQUIRE(word == g.left_multiply(message));
    REQUIRE(code.is_codeword(word));
    REQUIRE(code.extract_message(word) == message);
    for (int errors = 0; errors <= code.t(); ++errors) {
      const DecodeResult r = code.decode(with_errors(word, errors, q));
      REQUIRE(r.success);
      REQUIRE(r.corrected == errors);
      REQUIRE(r.codeword == word);
      REQUIRE(r.message == message);
    }
    // Beyond t: a declared success must be a codeword at the reported distance.
    const Word bad = with_errors(word, code.t() + 1, q);
    const DecodeResult r = code.decode(bad);
    if (r.success) {
      REQUIRE(code.is_codeword(r.codeword));
      int distance = 0;
      for (std::size_t i = 0; i < bad.size(); ++i) distance += bad[i] != r.codeword[i];
      REQUIRE(distance == r.corrected);
    } else {
      REQUIRE(r.codeword == bad);
      REQUIRE(r.corrected == 0);
    }
  }
}

}  // namespace code_checks
