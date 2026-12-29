#include <bit>

#include "code_checks.hpp"
#include "fec_bench/hamming_code.hpp"
#include "fec_bench/modified_codes.hpp"
#include "fec_bench/reed_solomon_code.hpp"

using namespace code_checks;

TEST_CASE("BCH generator polynomials match the published tables") {
  REQUIRE(BCHCode(15, 1).generator_poly() == GFPoly::from_binary(0b10011));
  REQUIRE(BCHCode(15, 2).generator_poly() == GFPoly::from_binary(0b111010001));
  REQUIRE(BCHCode(15, 3).generator_poly() == GFPoly::from_binary(0b10100110111));
  REQUIRE(BCHCode(31, 2).generator_poly() == GFPoly::from_binary(03551));
  REQUIRE(BCHCode(31, 3).generator_poly() == GFPoly::from_binary(0107657));
  REQUIRE(BCHCode(63, 2).generator_poly() == GFPoly::from_binary(012471));
}

TEST_CASE("BCH codes") {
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
  REQUIRE(BCHCode(255, 2).k() == 239);
  REQUIRE(BCHCode(15, 3).minimum_distance() == 7);
  REQUIRE_THROWS_AS(BCHCode(16, 2), std::invalid_argument);
  REQUIRE_THROWS_AS(BCHCode(15, 0), std::invalid_argument);
}

TEST_CASE("the Golay code is a non-primitive BCH code") {
  const BCHCode golay(23, 2);
  REQUIRE(golay.k() == 12);
  REQUIRE(golay.minimum_distance() == 7);
  check_code(golay);
  // Its syndrome-table decoder reaches t = 3, as the code is perfect.
  const CyclicCode table(23, golay.generator_poly());
  REQUIRE(table.t() == 3);
  check_code(table);
}

TEST_CASE("BCH(15,5) corrects every pattern of up to 3 errors") {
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
    REQUIRE((result.success && result.codeword == word));
    ++patterns;
  }
  REQUIRE(patterns == 1 + 15 + 105 + 455);
}

TEST_CASE("BCH from a generator polynomial recovers its roots") {
  const BCHCode reference(255, 5);
  const auto code = BCHCode::from_generator_poly(255, reference.generator_poly());
  REQUIRE(code->first_root() == 1);
  REQUIRE(code->t() >= 5);
  check_code(*code, 30);
}

TEST_CASE("Reed-Solomon codes") {
  // Textbook RS(7,3): x^4 + a^3 x^3 + x^2 + a x + a^3
  const GaloisField gf8(3);
  const auto alpha = [&](int exponent) {
    return gf8.exp(exponent);
  };
  REQUIRE(ReedSolomonCode(7, 3).generator_poly() ==
          GFPoly(gf8, {1, alpha(3), 1, alpha(1), alpha(3)}));

  check_code(ReedSolomonCode(7, 3));
  check_code(ReedSolomonCode(15, 9));
  check_code(ReedSolomonCode(15, 8));                               // odd n-k
  check_code(ReedSolomonCode(255, 239, GaloisField(8, 0x11D), 0));  // ITU-T G.709
  check_code(ReedSolomonCode(255, 223, GaloisField(8), 112), 30);
  check_code(ReedSolomonCode(51, 41, GaloisField(8)));  // n a proper divisor of 255
  REQUIRE(ReedSolomonCode(7, 3).minimum_distance() == 5);
  REQUIRE_THROWS_AS(ReedSolomonCode(100, 50), std::invalid_argument);
  REQUIRE_THROWS_AS(ReedSolomonCode(100, 50, GaloisField(8)), std::invalid_argument);
}

TEST_CASE("shortened codes") {
  const auto mother = std::make_shared<ReedSolomonCode>(1023, 993, GaloisField(10), 0);
  const ShortenedCode kp4(mother, 479);  // IEEE 802.3 RS(544,514)
  REQUIRE(kp4.n() == 544);
  REQUIRE(kp4.k() == 514);
  REQUIRE(kp4.t() == 15);
  check_code(kp4, 3);
  check_code(ShortenedCode(std::make_shared<BCHCode>(63, 3), 20));
  REQUIRE_THROWS_AS(ShortenedCode(mother, 993), std::invalid_argument);
  REQUIRE_THROWS_AS(ShortenedCode(nullptr, 1), std::invalid_argument);
}

TEST_CASE("extended codes correct t and detect t+1 errors") {
  const ExtendedCode hamming(std::make_shared<HammingCode>(3));
  REQUIRE(hamming.minimum_distance() == 4);
  const ExtendedCode bch(std::make_shared<BCHCode>(255, 2));
  REQUIRE(bch.n() == 256);
  for (const ExtendedCode* code : {&hamming, &bch}) {
    check_code(*code);
    for (int trial = 0; trial < 300; ++trial) {
      const Word word = code->encode(random_word(code->k(), 2));
      REQUIRE_FALSE(code->decode(with_errors(word, code->t() + 1, 2)).success);
    }
  }
}
