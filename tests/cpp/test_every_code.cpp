// What every linear code must satisfy.

#include <gtest/gtest.h>

#include <functional>
#include <memory>
#include <ostream>
#include <string>

#include "fec_bench/hamming_code.hpp"
#include "fec_bench/modified_codes.hpp"
#include "fec_bench/reed_solomon_code.hpp"
#include "random_words.hpp"

using namespace random_words;

namespace {

using CodePointer = std::shared_ptr<const LinearBlockCode>;

struct CodeCase {
  std::string label;
  std::function<CodePointer()> make;
  int trials = 100;
};

void PrintTo(const CodeCase& code_case, std::ostream* stream) {  // NOLINT(*-identifier-naming)
  *stream << code_case.label;
}

template <typename Code, typename... Arguments>
std::function<CodePointer()> code_of(const Arguments&... arguments) {
  return [=] {
    return std::make_shared<Code>(arguments...);
  };
}

CodePointer golay_with_a_syndrome_table() {
  return std::make_shared<CyclicCode>(23, BCHCode(23, 2).generator_poly());
}

CodePointer bch_from_its_generator_poly() {
  return BCHCode::from_generator_poly(255, BCHCode(255, 5).generator_poly());
}

// Read with the default polynomial, the roots of this code have a shorter run: t = 1, not 2.
CodePointer bch_from_another_primitive_poly() {
  return BCHCode::from_generator_poly(127, BCHCode(127, 2, 0x8F).generator_poly());
}

CodePointer kp4() {  // IEEE 802.3 RS(544,514)
  const auto mother = std::make_shared<ReedSolomonCode>(1023, 993, GaloisField(10), 0);
  return std::make_shared<ShortenedCode>(mother, 479);
}

CodePointer shortened_bch() {
  return std::make_shared<ShortenedCode>(std::make_shared<BCHCode>(63, 3), 20);
}

CodePointer extended_hamming() {
  return std::make_shared<ExtendedCode>(std::make_shared<HammingCode>(3));
}

CodePointer extended_bch() {
  return std::make_shared<ExtendedCode>(std::make_shared<BCHCode>(255, 2));
}

CodePointer not_systematic() {
  return std::make_shared<LinearBlockCode>(
      GFMatrix(GaloisField(1), 2, 5, {1, 1, 1, 0, 1, 0, 1, 0, 1, 1}));
}

// Column 1 repeats column 0, so no systematic form exists without permuting.
CodePointer repeated_column() {
  return std::make_shared<LinearBlockCode>(
      GFMatrix(GaloisField(1), 2, 6, {1, 1, 1, 0, 1, 0, 0, 0, 1, 1, 1, 1}));
}

CodePointer from_parity_check() {
  return LinearBlockCode::from_parity_check(
      GFMatrix(GaloisField(1), 4, 7, {1, 1, 1, 0, 1, 0, 0,     //
                                      1, 1, 0, 1, 0, 1, 0,     //
                                      1, 0, 1, 1, 0, 0, 1,     //
                                      0, 0, 1, 1, 1, 1, 0}));  // redundant: row 0 + row 1
}

const std::vector<CodeCase> every_code{
    {"Hamming_2", code_of<HammingCode>(2)},
    {"Hamming_3", code_of<HammingCode>(3)},
    {"Hamming_4", code_of<HammingCode>(4)},
    {"Hamming_5", code_of<HammingCode>(5)},
    {"Hamming_6", code_of<HammingCode>(6)},
    {"Hamming_7", code_of<HammingCode>(7)},
    {"Hamming_8", code_of<HammingCode>(8)},
    {"Hamming_4_other_polynomial", code_of<HammingCode>(4, 0b11001)},
    {"Cyclic_15_11", code_of<CyclicCode>(15, GFPoly::from_binary(0b10011))},
    {"Linear_not_systematic", not_systematic},
    {"Linear_repeated_column", repeated_column},
    {"Linear_from_parity_check", from_parity_check},
    {"BCH_15_t2", code_of<BCHCode>(15, 2)},
    {"BCH_15_t3", code_of<BCHCode>(15, 3)},
    {"BCH_31_t5", code_of<BCHCode>(31, 5)},
    {"BCH_63_t4", code_of<BCHCode>(63, 4)},
    {"BCH_255_t2", code_of<BCHCode>(255, 2)},
    {"BCH_255_t18", code_of<BCHCode>(255, 18), 30},
    {"BCH_1023_t4", code_of<BCHCode>(1023, 4), 10},
    {"BCH_63_t3_first_root_0", code_of<BCHCode>(63, 3, 0, 0)},
    {"BCH_63_t3_wide_sense", code_of<BCHCode>(63, 3, 0, 5)},
    {"BCH_21_t2_not_primitive", code_of<BCHCode>(21, 2)},
    {"BCH_255_from_generator_poly", bch_from_its_generator_poly, 30},
    {"BCH_127_from_another_primitive_poly", bch_from_another_primitive_poly},
    {"Golay_as_BCH", code_of<BCHCode>(23, 2)},
    {"Golay_with_a_syndrome_table", golay_with_a_syndrome_table},
    {"RS_7_3", code_of<ReedSolomonCode>(7, 3)},
    {"RS_15_9", code_of<ReedSolomonCode>(15, 9)},
    {"RS_15_8_odd_parity", code_of<ReedSolomonCode>(15, 8)},
    {"RS_255_239_G709", code_of<ReedSolomonCode>(255, 239, GaloisField(8, 0x11D), 0)},
    {"RS_255_223", code_of<ReedSolomonCode>(255, 223, GaloisField(8), 112), 30},
    {"RS_51_41_divisor_of_255", code_of<ReedSolomonCode>(51, 41, GaloisField(8))},
    {"Shortened_RS_544_514", kp4, 3},
    {"Shortened_BCH_43_25", shortened_bch},
    {"Extended_Hamming_8_4", extended_hamming},
    {"Extended_BCH_256_239", extended_bch},
};

int distance(const Word& first, const Word& second) {
  int count = 0;
  for (std::size_t index = 0; index < first.size(); ++index) {
    count += first[index] != second[index];
  }
  return count;
}

class EveryCodeTest : public testing::TestWithParam<CodeCase> {
 protected:
  CodePointer code = GetParam().make();
  std::uint32_t order = code->field().order();
  std::size_t message_length = static_cast<std::size_t>(code->message_length());
  std::size_t codeword_length = static_cast<std::size_t>(code->codeword_length());
};

TEST_P(EveryCodeTest, GeneratorAndParityCheckMatricesAreOrthogonal) {
  // Act
  const GFMatrix& generator = code->generator_matrix();
  const GFMatrix& parity_check = code->parity_check_matrix();

  // Assert
  ASSERT_EQ(generator.rows(), message_length);
  ASSERT_EQ(generator.cols(), codeword_length);
  ASSERT_EQ(parity_check.rows(), codeword_length - message_length);
  ASSERT_TRUE((generator * parity_check.transpose()).is_zero());
}

TEST_P(EveryCodeTest, EncodesWithTheGeneratorMatrix) {
  for (int trial = 0; trial < GetParam().trials; ++trial) {
    // Arrange
    const Word message = random_word(code->message_length(), order);

    // Act
    const Word word = code->encode(message);

    // Assert
    ASSERT_EQ(word, code->generator_matrix().left_multiply(message));
    ASSERT_TRUE(code->is_codeword(word));
    ASSERT_EQ(code->extract_message(word), message);
  }
}

TEST_P(EveryCodeTest, CorrectsUpToItsCapability) {
  for (int trial = 0; trial < GetParam().trials; ++trial) {
    for (int errors = 0; errors <= code->correctable_errors(); ++errors) {
      // Arrange
      const Word message = random_word(code->message_length(), order);
      const Word word = code->encode(message);
      const Word received = with_errors(word, errors, order);

      // Act
      const DecodeResult result = code->decode(received);

      // Assert
      ASSERT_TRUE(result.success);
      ASSERT_EQ(result.corrected, errors);
      ASSERT_EQ(result.codeword, word);
      ASSERT_EQ(result.message, message);
      ASSERT_EQ(result.syndrome, Word(codeword_length - message_length, 0));
    }
  }
}

// Beyond t, a declared success must be a codeword at the reported distance.
TEST_P(EveryCodeTest, IsConsistentBeyondItsCapability) {
  for (int trial = 0; trial < GetParam().trials; ++trial) {
    // Arrange
    const Word word = code->encode(random_word(code->message_length(), order));
    const Word received = with_errors(word, code->correctable_errors() + 1, order);

    // Act
    const DecodeResult result = code->decode(received);

    // Assert
    ASSERT_EQ(result.syndrome, code->syndrome(result.codeword));
    ASSERT_EQ(result.success, code->is_codeword(result.codeword));
    ASSERT_EQ(result.corrected, distance(received, result.codeword));
    if (!result.success) {
      ASSERT_EQ(result.codeword, received);
    }
  }
}

INSTANTIATE_TEST_SUITE_P(Codes, EveryCodeTest, testing::ValuesIn(every_code),
                         [](const auto& info) { return info.param.label; });

}  // namespace
