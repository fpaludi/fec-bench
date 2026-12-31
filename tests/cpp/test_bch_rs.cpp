#include <gtest/gtest.h>

#include <bit>
#include <limits>
#include <map>

#include "fec_bench/hamming_code.hpp"
#include "fec_bench/modified_codes.hpp"
#include "fec_bench/reed_solomon_code.hpp"
#include "random_words.hpp"

using namespace random_words;

TEST(BCHCodeTest, GeneratorPolynomialsMatchPublishedTables) {
  // Act and assert
  ASSERT_EQ(BCHCode(15, 1).generator_poly(), GFPoly::from_binary(0b10011));
  ASSERT_EQ(BCHCode(15, 2).generator_poly(), GFPoly::from_binary(0b111010001));
  ASSERT_EQ(BCHCode(15, 3).generator_poly(), GFPoly::from_binary(0b10100110111));
  ASSERT_EQ(BCHCode(31, 2).generator_poly(), GFPoly::from_binary(03551));
  ASSERT_EQ(BCHCode(31, 3).generator_poly(), GFPoly::from_binary(0107657));
  ASSERT_EQ(BCHCode(63, 2).generator_poly(), GFPoly::from_binary(012471));
}

TEST(BCHCodeTest, MessageLengthAndMinimumDistance) {
  // Act and assert
  ASSERT_EQ(BCHCode(255, 2).message_length(), 239);
  ASSERT_EQ(BCHCode(15, 3).minimum_distance(), 7);
}

TEST(BCHCodeTest, RejectsBadDefinitions) {
  // Act and assert
  ASSERT_THROW(BCHCode(16, 2), std::invalid_argument);
  ASSERT_THROW(BCHCode(15, 0), std::invalid_argument);
}

TEST(BCHCodeTest, GolayIsANonPrimitiveBCHCode) {
  // Act
  const BCHCode golay(23, 2);

  // Assert
  ASSERT_EQ(golay.message_length(), 12);
  ASSERT_EQ(golay.minimum_distance(), 7);
}

// The code is perfect, so its syndrome table reaches t = 3, one more than the BCH decoder.
TEST(BCHCodeTest, SyndromeTableOfTheGolayCodeCorrects3Errors) {
  // Arrange
  const CyclicCode golay(23, BCHCode(23, 2).generator_poly());

  // Act
  const int capability = golay.correctable_errors();

  // Assert
  ASSERT_EQ(capability, 3);
}

TEST(BCHCodeTest, CorrectsEveryPatternOfUpTo3Errors) {
  const BCHCode code(15, 3);
  const Word word = code.encode(Word{1, 0, 1, 1, 0});
  int patterns = 0;
  for (unsigned mask = 0; mask < (1u << 15); ++mask) {
    if (std::popcount(mask) > 3) {
      continue;
    }
    // Arrange
    Word received = word;
    for (std::size_t index = 0; index < 15; ++index) {
      received[index] ^= (mask >> index) & 1;
    }

    // Act
    const DecodeResult result = code.decode(received);

    // Assert
    ASSERT_TRUE(result.success);
    ASSERT_EQ(result.codeword, word);
    ++patterns;
  }
  ASSERT_EQ(patterns, 1 + 15 + 105 + 455);
}

TEST(BCHCodeTest, FromGeneratorPolyRecoversItsRoots) {
  // Arrange
  const GFPoly generator = BCHCode(255, 5).generator_poly();

  // Act
  const auto code = BCHCode::from_generator_poly(255, generator);

  // Assert
  ASSERT_EQ(code->generator_poly(), generator);
  // The roots are beta^1 to beta^10: neither 0 nor 11 is in the cyclotomic coset of
  // 1, 3, 5, 7 or 9 modulo 255, so the run cannot be longer.
  ASSERT_EQ(code->first_root(), 1);
  ASSERT_EQ(code->designed_distance(), 11);
  ASSERT_EQ(code->correctable_errors(), 5);
}

// g(x) = (x^4 + x + 1)(x^2 + x + 1) has the roots beta^1, 2, 4, 8 and beta^5, 10. The longest
// run is beta^1, beta^2, so t = 1, and the decoder's syndromes do not see beta^5 and beta^10.
TEST(BCHCodeTest, AcceptsOnlyCodewordsWhenTheGeneratorHasMoreRoots) {
  const unsigned generator = 0b1111001;
  const auto code = BCHCode::from_generator_poly(15, GFPoly::from_binary(generator));
  ASSERT_EQ(code->correctable_errors(), 1);
  // Every word within one error of a codeword, with that codeword. The codewords are the
  // multiples of g(x), and the distance is at least 3, so no word is close to two of them.
  std::map<unsigned, unsigned> closest;
  for (unsigned factor = 0; factor < (1u << 9); ++factor) {
    unsigned codeword = 0;
    for (unsigned shift = 0; shift < 9; ++shift) {
      codeword ^= ((factor >> shift) & 1) * (generator << shift);
    }
    closest[codeword] = codeword;
    for (unsigned position = 0; position < 15; ++position) {
      closest[codeword ^ (1u << position)] = codeword;
    }
  }
  ASSERT_EQ(closest.size(), 512u * 16u);
  const auto to_word = [](unsigned bits) {  // highest degree first
    Word word;
    for (int degree = 14; degree >= 0; --degree) {
      word.push_back((bits >> degree) & 1);
    }
    return word;
  };
  for (unsigned bits = 0; bits < (1u << 15); ++bits) {
    // Arrange
    const Word received = to_word(bits);
    const auto found = closest.find(bits);
    const bool correctable = found != closest.end();
    const unsigned expected = correctable ? found->second : bits;
    const Word codeword = to_word(expected);

    // Act
    const DecodeResult result = code->decode(received);

    // Assert
    ASSERT_EQ(result.success, correctable);
    ASSERT_EQ(result.corrected, std::popcount(bits ^ expected));
    ASSERT_EQ(result.codeword, codeword);
    ASSERT_EQ(result.message, Word(codeword.begin(), codeword.begin() + 9));
  }
}

TEST(ReedSolomonCodeTest, MatchesTheTextbookCode) {
  // Arrange
  // RS(7,3): x^4 + a^3 x^3 + x^2 + a x + a^3
  const GaloisField gf8(3);
  const GFPoly expected(gf8, {1, gf8.exp(3), 1, gf8.exp(1), gf8.exp(3)});

  // Act
  const ReedSolomonCode code(7, 3);

  // Assert
  ASSERT_EQ(code.generator_poly(), expected);
  ASSERT_EQ(code.minimum_distance(), 5);
}

TEST(ReedSolomonCodeTest, RejectsLengthsThatDoNotFitTheField) {
  // Act and assert
  ASSERT_THROW(ReedSolomonCode(100, 50), std::invalid_argument);
  ASSERT_THROW(ReedSolomonCode(100, 50, GaloisField(8)), std::invalid_argument);
}

TEST(ReedSolomonCodeTest, CorrectsErrorsWithTheLowestFirstRoots) {
  const int lowest = std::numeric_limits<int>::min();
  for (const int first_root : {lowest, lowest + 1}) {
    // Arrange
    // 2^4 = 1 modulo 15, so -2^31 = -2^3 = 7: these are the codes with first root 7 and 8.
    const ReedSolomonCode same_code(15, 9, GaloisField(4), first_root == lowest ? 7 : 8);
    const ReedSolomonCode code(15, 9, GaloisField(4), first_root);
    const Word message{1, 2, 3, 4, 5, 6, 7, 8, 9};
    const Word word = same_code.encode(message);
    Word received = word;
    received[0] ^= 3;
    received[7] ^= 12;
    received[14] ^= 5;

    // Act
    const DecodeResult result = code.decode(received);

    // Assert
    ASSERT_TRUE(result.success);
    ASSERT_EQ(result.corrected, 3);
    ASSERT_EQ(result.codeword, word);
    ASSERT_EQ(result.message, message);
  }
}

TEST(ShortenedCodeTest, KeepsTheCapabilityOfItsMotherCode) {
  // Arrange
  const auto mother = std::make_shared<ReedSolomonCode>(1023, 993, GaloisField(10), 0);

  // Act
  const ShortenedCode kp4(mother, 479);  // IEEE 802.3 RS(544,514)

  // Assert
  ASSERT_EQ(kp4.codeword_length(), 544);
  ASSERT_EQ(kp4.message_length(), 514);
  ASSERT_EQ(kp4.correctable_errors(), 15);
}

TEST(ShortenedCodeTest, RejectsBadDefinitions) {
  // Arrange
  const auto mother = std::make_shared<ReedSolomonCode>(1023, 993, GaloisField(10), 0);

  // Act and assert
  ASSERT_THROW(ShortenedCode(mother, 993), std::invalid_argument);
  ASSERT_THROW(ShortenedCode(nullptr, 1), std::invalid_argument);
}

TEST(ExtendedCodeTest, AddsOneParityBit) {
  // Act
  const ExtendedCode hamming(std::make_shared<HammingCode>(3));
  const ExtendedCode bch(std::make_shared<BCHCode>(255, 2));

  // Assert
  ASSERT_EQ(hamming.minimum_distance(), 4);
  ASSERT_EQ(bch.codeword_length(), 256);
}

TEST(ExtendedCodeTest, DetectsOneErrorMoreThanItCorrects) {
  const ExtendedCode hamming(std::make_shared<HammingCode>(3));
  const ExtendedCode bch(std::make_shared<BCHCode>(255, 2));
  for (const ExtendedCode* code : {&hamming, &bch}) {
    for (int trial = 0; trial < 300; ++trial) {
      // Arrange
      const Word word = code->encode(random_word(code->message_length(), 2));
      const Word received = with_errors(word, code->correctable_errors() + 1, 2);

      // Act
      const DecodeResult result = code->decode(received);

      // Assert
      ASSERT_FALSE(result.success);
    }
  }
}
