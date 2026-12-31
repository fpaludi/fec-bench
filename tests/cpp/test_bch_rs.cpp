#include <bit>

#include "code_checks.hpp"
#include "fec_bench/hamming_code.hpp"
#include "fec_bench/modified_codes.hpp"
#include "fec_bench/reed_solomon_code.hpp"

using namespace code_checks;

TEST(BCHCodeTest, GeneratorPolynomialsMatchPublishedTables) {
  ASSERT_EQ(BCHCode(15, 1).generator_poly(), GFPoly::from_binary(0b10011));
  ASSERT_EQ(BCHCode(15, 2).generator_poly(), GFPoly::from_binary(0b111010001));
  ASSERT_EQ(BCHCode(15, 3).generator_poly(), GFPoly::from_binary(0b10100110111));
  ASSERT_EQ(BCHCode(31, 2).generator_poly(), GFPoly::from_binary(03551));
  ASSERT_EQ(BCHCode(31, 3).generator_poly(), GFPoly::from_binary(0107657));
  ASSERT_EQ(BCHCode(63, 2).generator_poly(), GFPoly::from_binary(012471));
}

TEST(BCHCodeTest, EncodesAndDecodes) {
  check_code(BCHCode(15, 2));
  check_code(BCHCode(15, 3));
  check_code(BCHCode(31, 5));
  check_code(BCHCode(63, 4));
  check_code(BCHCode(255, 2));
  check_code(BCHCode(255, 18), 30);
  check_code(BCHCode(1023, 4), 10);
  check_code(BCHCode(63, 3, 0, 0));  // b = 0
  check_code(BCHCode(63, 3, 0, 5));  // wide sense
  check_code(BCHCode(21, 2));        // non-primitive length
  ASSERT_EQ(BCHCode(255, 2).message_length(), 239);
  ASSERT_EQ(BCHCode(15, 3).minimum_distance(), 7);
  ASSERT_THROW(BCHCode(16, 2), std::invalid_argument);
  ASSERT_THROW(BCHCode(15, 0), std::invalid_argument);
}

TEST(BCHCodeTest, GolayIsANonPrimitiveBCHCode) {
  const BCHCode golay(23, 2);
  ASSERT_EQ(golay.message_length(), 12);
  ASSERT_EQ(golay.minimum_distance(), 7);
  check_code(golay);
  // Its syndrome-table decoder reaches t = 3, as the code is perfect.
  const CyclicCode table(23, golay.generator_poly());
  ASSERT_EQ(table.correctable_errors(), 3);
  check_code(table);
}

TEST(BCHCodeTest, CorrectsEveryPatternOfUpTo3Errors) {
  const BCHCode code(15, 3);
  const Word word = code.encode(Word{1, 0, 1, 1, 0});
  int patterns = 0;
  for (unsigned mask = 0; mask < (1u << 15); ++mask) {
    if (std::popcount(mask) > 3) {
      continue;
    }
    Word received = word;
    for (std::size_t index = 0; index < 15; ++index) {
      received[index] ^= (mask >> index) & 1;
    }
    const DecodeResult result = code.decode(received);
    ASSERT_TRUE((result.success && result.codeword == word));
    ++patterns;
  }
  ASSERT_EQ(patterns, 1 + 15 + 105 + 455);
}

TEST(BCHCodeTest, FromGeneratorPolyRecoversItsRoots) {
  const BCHCode reference(255, 5);
  const auto code = BCHCode::from_generator_poly(255, reference.generator_poly());
  ASSERT_EQ(code->generator_poly(), reference.generator_poly());
  // The roots are beta^1 to beta^10: neither 0 nor 11 is in the cyclotomic coset of
  // 1, 3, 5, 7 or 9 modulo 255, so the run cannot be longer.
  ASSERT_EQ(code->first_root(), 1);
  ASSERT_EQ(code->designed_distance(), 11);
  ASSERT_EQ(code->correctable_errors(), 5);
  check_code(*code, 30);
}

TEST(ReedSolomonCodeTest, EncodesAndDecodes) {
  // Textbook RS(7,3): x^4 + a^3 x^3 + x^2 + a x + a^3
  const GaloisField gf8(3);
  const auto alpha = [&](int exponent) {
    return gf8.exp(exponent);
  };
  ASSERT_EQ(ReedSolomonCode(7, 3).generator_poly(),
            GFPoly(gf8, {1, alpha(3), 1, alpha(1), alpha(3)}));

  check_code(ReedSolomonCode(7, 3));
  check_code(ReedSolomonCode(15, 9));
  check_code(ReedSolomonCode(15, 8));                               // odd n-k
  check_code(ReedSolomonCode(255, 239, GaloisField(8, 0x11D), 0));  // ITU-T G.709
  check_code(ReedSolomonCode(255, 223, GaloisField(8), 112), 30);
  check_code(ReedSolomonCode(51, 41, GaloisField(8)));  // n a proper divisor of 255
  ASSERT_EQ(ReedSolomonCode(7, 3).minimum_distance(), 5);
  ASSERT_THROW(ReedSolomonCode(100, 50), std::invalid_argument);
  ASSERT_THROW(ReedSolomonCode(100, 50, GaloisField(8)), std::invalid_argument);
}

TEST(ShortenedCodeTest, EncodesAndDecodes) {
  const auto mother = std::make_shared<ReedSolomonCode>(1023, 993, GaloisField(10), 0);
  const ShortenedCode kp4(mother, 479);  // IEEE 802.3 RS(544,514)
  ASSERT_EQ(kp4.codeword_length(), 544);
  ASSERT_EQ(kp4.message_length(), 514);
  ASSERT_EQ(kp4.correctable_errors(), 15);
  check_code(kp4, 3);
  check_code(ShortenedCode(std::make_shared<BCHCode>(63, 3), 20));
  ASSERT_THROW(ShortenedCode(mother, 993), std::invalid_argument);
  ASSERT_THROW(ShortenedCode(nullptr, 1), std::invalid_argument);
}

TEST(ExtendedCodeTest, CorrectsTAndDetectsOneMore) {
  const ExtendedCode hamming(std::make_shared<HammingCode>(3));
  ASSERT_EQ(hamming.minimum_distance(), 4);
  const ExtendedCode bch(std::make_shared<BCHCode>(255, 2));
  ASSERT_EQ(bch.codeword_length(), 256);
  for (const ExtendedCode* code : {&hamming, &bch}) {
    check_code(*code);
    for (int trial = 0; trial < 300; ++trial) {
      const Word word = code->encode(random_word(code->message_length(), 2));
      ASSERT_FALSE(code->decode(with_errors(word, code->correctable_errors() + 1, 2)).success);
    }
  }
}
