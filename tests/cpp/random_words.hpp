#pragma once

#include <algorithm>
#include <random>
#include <vector>

#include "fec_bench/galois_field.hpp"

namespace random_words {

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

/// Changes `count` symbols of the word, each to a different value.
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

}  // namespace random_words
