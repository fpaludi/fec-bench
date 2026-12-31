#pragma once

#include <gtest/gtest.h>

#include <algorithm>
#include <random>
#include <vector>

#include "fec_bench/linear_block_code.hpp"

namespace code_checks {

using namespace fec_bench;
using Word = std::vector<Symbol>;

inline std::mt19937 rng(7);

inline Word random_word(int length, std::uint32_t order) {
  Word word(static_cast<std::size_t>(length));
  for (Symbol& symbol : word) {
    symbol = static_cast<Symbol>(rng() % order);
  }
  return word;
}

inline Word with_errors(Word word, int count, std::uint32_t order) {
  std::vector<std::size_t> positions(word.size());
  for (std::size_t index = 0; index < positions.size(); ++index) {
    positions[index] = index;
  }
  std::shuffle(positions.begin(), positions.end(), rng);
  for (int index = 0; index < count; ++index) {
    word[positions[static_cast<std::size_t>(index)]] ^=
        static_cast<Symbol>(1 + rng() % (order - 1));
  }
  return word;
}

/// What every linear code must satisfy.
inline void check_code(const LinearBlockCode& code, int trials = 100) {
  SCOPED_TRACE(code.name());
  const std::uint32_t order = code.field().order();
  const GFMatrix& generator = code.generator_matrix();
  const GFMatrix& parity_check = code.parity_check_matrix();
  ASSERT_EQ(generator.rows(), static_cast<std::size_t>(code.message_length()));
  ASSERT_EQ(generator.cols(), static_cast<std::size_t>(code.codeword_length()));
  ASSERT_EQ(parity_check.rows(),
            static_cast<std::size_t>(code.codeword_length() - code.message_length()));
  ASSERT_TRUE((generator * parity_check.transpose()).is_zero());
  for (int trial = 0; trial < trials; ++trial) {
    const Word message = random_word(code.message_length(), order);
    const Word word = code.encode(message);
    ASSERT_EQ(word, generator.left_multiply(message));
    ASSERT_TRUE(code.is_codeword(word));
    ASSERT_EQ(code.extract_message(word), message);
    for (int errors = 0; errors <= code.correctable_errors(); ++errors) {
      const DecodeResult result = code.decode(with_errors(word, errors, order));
      ASSERT_TRUE(result.success);
      ASSERT_EQ(result.corrected, errors);
      ASSERT_EQ(result.codeword, word);
      ASSERT_EQ(result.message, message);
      ASSERT_EQ(result.syndrome, Word(parity_check.rows(), 0));
    }
    // Beyond t: a declared success must be a codeword at the reported distance.
    const Word bad = with_errors(word, code.correctable_errors() + 1, order);
    const DecodeResult result = code.decode(bad);
    ASSERT_EQ(result.syndrome, code.syndrome(result.codeword));
    ASSERT_EQ(result.success, code.is_codeword(result.codeword));
    if (result.success) {
      int distance = 0;
      for (std::size_t index = 0; index < bad.size(); ++index) {
        distance += bad[index] != result.codeword[index];
      }
      ASSERT_EQ(distance, result.corrected);
    } else {
      ASSERT_EQ(result.codeword, bad);
      ASSERT_EQ(result.corrected, 0);
    }
  }
}

}  // namespace code_checks
