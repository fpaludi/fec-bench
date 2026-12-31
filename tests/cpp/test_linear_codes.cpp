#include <gtest/gtest.h>

#include "fec_bench/cyclic_code.hpp"
#include "fec_bench/hamming_code.hpp"

using namespace fec_bench;
using Word = std::vector<Symbol>;

TEST(HammingCodeTest, HasMinimumDistance3) {
  // Arrange
  const HammingCode code(3);

  // Act
  const int distance = code.minimum_distance();

  // Assert
  ASSERT_EQ(distance, 3);
}

TEST(HammingCodeTest, RejectsBadDefinitions) {
  // Act and assert
  ASSERT_THROW(HammingCode(1), std::invalid_argument);
  ASSERT_THROW(HammingCode(40), std::invalid_argument);
}

TEST(HammingCodeTest, IsTheCyclicCodeOfItsPrimitivePolynomial) {
  // Arrange
  const CyclicCode cyclic(15, GFPoly::from_binary(0b10011));

  // Act
  const HammingCode hamming(4);

  // Assert
  ASSERT_EQ(hamming.generator_matrix(), cyclic.generator_matrix());
}

TEST(LinearBlockCodeTest, AcceptsAGeneratorThatIsNotSystematic) {
  // Arrange
  const GFMatrix generator(GaloisField(1), 2, 5, {1, 1, 1, 0, 1, 0, 1, 0, 1, 1});

  // Act
  const LinearBlockCode code(generator);

  // Assert
  ASSERT_FALSE(code.is_systematic());
  ASSERT_EQ(code.minimum_distance(), 3);
}

TEST(LinearBlockCodeTest, FromParityCheckIgnoresARedundantRow) {
  // Arrange
  const HammingCode hamming(3);
  const GFMatrix& parity_check = hamming.parity_check_matrix();
  std::vector<Symbol> rows(parity_check.data());
  for (std::size_t col = 0; col < 7; ++col) {
    rows.push_back(parity_check(0, col) ^ parity_check(1, col));
  }
  const GFMatrix redundant(GaloisField(1), 4, 7, rows);

  // Act
  const auto code = LinearBlockCode::from_parity_check(redundant);

  // Assert
  ASSERT_EQ(code->generator_matrix(), hamming.generator_matrix());
}

TEST(LinearBlockCodeTest, RejectsDependentGeneratorRows) {
  // Arrange
  const GFMatrix dependent(GaloisField(1), 2, 3, {1, 0, 1, 1, 0, 1});

  // Act and assert
  ASSERT_THROW(LinearBlockCode{dependent}, std::invalid_argument);
}

TEST(LinearBlockCodeTest, ValidatesInputs) {
  // Arrange
  const HammingCode code(4);

  // Act and assert
  ASSERT_THROW(code.encode(Word(10)), std::invalid_argument);
  ASSERT_THROW(code.decode(Word(14)), std::invalid_argument);
  ASSERT_THROW(code.encode(Word(11, 2)), std::invalid_argument);
}

TEST(CyclicCodeTest, MatricesFromPolynomialsDescribeTheSameCode) {
  // Arrange
  const GaloisField field(4);
  const GFPoly generator = GFPoly::from_roots(
      field, {field.exp(1), field.exp(2), field.exp(3), field.exp(4), field.exp(5), field.exp(6)});

  // Act
  const auto g_sys = CyclicCode::generator_matrix_from_poly(15, generator, true);
  const auto g_raw = CyclicCode::generator_matrix_from_poly(15, generator, false);
  const auto h_sys = CyclicCode::parity_check_matrix_from_poly(15, generator, true);
  const auto h_raw = CyclicCode::parity_check_matrix_from_poly(15, generator, false);

  // Assert
  ASSERT_EQ(g_raw.rref(), g_sys);
  ASSERT_EQ(h_raw.rref(), h_sys.rref());
  for (const auto& generator_matrix : {g_sys, g_raw}) {
    for (const auto& check_matrix : {h_sys, h_raw}) {
      ASSERT_TRUE((generator_matrix * check_matrix.transpose()).is_zero());
    }
  }
}

TEST(CyclicCodeTest, RejectsALengthThatItsPolynomialDoesNotDivide) {
  // Arrange
  const GFPoly generator = GFPoly::from_binary(0b10011);

  // Act and assert
  ASSERT_THROW(CyclicCode(14, generator), std::invalid_argument);
}
