#include <gtest/gtest.h>

#include <bit>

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
