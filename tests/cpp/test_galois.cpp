#include <gtest/gtest.h>

#include <random>

#include "fec_bench/gf_matrix.hpp"
#include "fec_bench/gf_poly.hpp"

using namespace fec_bench;

namespace {

std::vector<Symbol> random_symbols(std::mt19937& rng, int count, std::uint32_t order) {
  std::vector<Symbol> symbols;
  for (int index = 0; index < count; ++index) {
    symbols.push_back(static_cast<Symbol>(rng() % order));
  }
  return symbols;
}

}  // namespace

TEST(GaloisFieldTest, EveryDefaultPolynomialIsPrimitive) {
  for (int degree = 1; degree <= 16; ++degree) {
    // Act
    const GaloisField field(degree);

    // Assert
    ASSERT_EQ(field.order(), (1u << degree));
    if (degree > 1) {
      ASSERT_EQ(field.alpha().multiplicative_order(), static_cast<int>(field.order()) - 1);
    }
  }
}

TEST(GaloisFieldTest, RejectsBadDefinitions) {
  // Act and assert
  ASSERT_THROW(GaloisField(8, 0x11B), std::invalid_argument);  // irreducible, not primitive
  ASSERT_THROW(GaloisField(4, 0x1F), std::invalid_argument);   // irreducible, not primitive
  ASSERT_THROW(GaloisField(4, 0x11), std::invalid_argument);   // (x+1)^4
  ASSERT_THROW(GaloisField(4, 0x12), std::invalid_argument);   // divisible by x
  ASSERT_THROW(GaloisField(4, 0x25), std::invalid_argument);   // wrong degree
  ASSERT_THROW(GaloisField(0), std::invalid_argument);
  ASSERT_THROW(GaloisField(17), std::invalid_argument);
}

TEST(GaloisFieldTest, AxiomsHoldExhaustivelyInGF16) {
  // Arrange
  const GaloisField field(4);

  // Act and assert
  for (Symbol first = 0; first < 16; ++first) {
    for (Symbol second = 0; second < 16; ++second) {
      ASSERT_EQ(field.mul(first, second), field.mul(second, first));
      if (second) {
        ASSERT_EQ(field.mul(field.div(first, second), second), first);
      }
      for (Symbol third = 0; third < 16; ++third) {
        ASSERT_EQ(field.mul(first, field.mul(second, third)),
                  field.mul(field.mul(first, second), third));
        ASSERT_EQ(field.mul(first, second ^ third),
                  (field.mul(first, second) ^ field.mul(first, third)));
      }
    }
  }
}

TEST(GaloisFieldTest, PowersOfElements) {
  // Arrange
  const GaloisField field(8, 0x11D);
  const GFElement alpha = field.alpha();

  // Act and assert
  ASSERT_EQ(alpha.pow(8).value(), 0x1D);
  ASSERT_EQ(alpha.pow(255), field(1));
  ASSERT_EQ(alpha.pow(-1) * alpha, field(1));
  ASSERT_EQ(field(0).pow(0), field(1));
}

TEST(GaloisFieldTest, LogIsTheExponentOfAlpha) {
  const GaloisField field(8, 0x11D);
  for (std::uint32_t value = 1; value < 256; ++value) {
    // Act
    const int exponent = field(value).log();

    // Assert
    ASSERT_EQ(field.alpha().pow(exponent), field(value));
  }
}

TEST(GaloisFieldTest, RejectsUndefinedOperations) {
  // Arrange
  const GaloisField field(8, 0x11D);

  // Act and assert
  ASSERT_THROW(field(0).log(), std::domain_error);
  ASSERT_THROW(field(0).inv(), std::domain_error);
  ASSERT_THROW(field(256), std::invalid_argument);
  ASSERT_THROW(field(1) + GaloisField(4)(1), std::invalid_argument);
}

TEST(GFPolyTest, DivisionGivesQuotientAndRemainder) {
  const GaloisField field(5);
  std::mt19937 rng(1);
  for (int trial = 0; trial < 200; ++trial) {
    // Arrange
    const GFPoly dividend(field, random_symbols(rng, 12, 32));
    const GFPoly divisor(field, random_symbols(rng, 5, 32));
    ASSERT_FALSE(divisor.is_zero());

    // Act
    const auto [quotient, remainder] = dividend.divmod(divisor);

    // Assert
    ASSERT_EQ(quotient * divisor + remainder, dividend);
    ASSERT_LT(remainder.degree(), divisor.degree());
  }
}

TEST(GFPolyTest, DerivativeFollowsTheProductRule) {
  const GaloisField field(5);
  std::mt19937 rng(1);
  for (int trial = 0; trial < 200; ++trial) {
    // Arrange
    const GFPoly first(field, random_symbols(rng, 12, 32));
    const GFPoly second(field, random_symbols(rng, 4, 32));

    // Act
    const GFPoly derivative = (first * second).derivative();

    // Assert
    ASSERT_EQ(derivative, first.derivative() * second + first * second.derivative());
  }
}

TEST(GFPolyTest, GcdContainsTheCommonFactor) {
  const GaloisField field(5);
  std::mt19937 rng(1);
  for (int trial = 0; trial < 200; ++trial) {
    // Arrange
    const GFPoly first(field, random_symbols(rng, 12, 32));
    const GFPoly second(field, random_symbols(rng, 5, 32));
    const GFPoly factor(field, random_symbols(rng, 4, 32));
    ASSERT_FALSE(second.is_zero());
    ASSERT_FALSE(factor.is_zero());

    // Act
    const GFPoly divisor = gcd(first * factor, second * factor);

    // Assert
    ASSERT_TRUE((divisor % factor).is_zero());
  }
}

TEST(GFPolyTest, MinimalPolynomialsInGF16) {
  // Arrange
  const GaloisField field(4);

  // Act and assert
  ASSERT_EQ(minimal_polynomial(field.alpha()), GFPoly::from_binary(0b10011));
  ASSERT_EQ(minimal_polynomial(field.alpha().pow(3)), GFPoly::from_binary(0b11111));
  ASSERT_EQ(minimal_polynomial(field.alpha().pow(5)), GFPoly::from_binary(0b111));
  ASSERT_EQ(minimal_polynomial(field.alpha().pow(7)), GFPoly::from_binary(0b11001));
  ASSERT_EQ(minimal_polynomial(field(1)), GFPoly::from_binary(0b11));
  ASSERT_EQ(minimal_polynomial(field(0)), GFPoly::from_binary(0b10));
}

TEST(GFMatrixTest, SelectsColumnsInTheGivenOrder) {
  // Arrange
  const GaloisField field(3);
  const GFMatrix matrix(field, 2, 3, {1, 2, 3, 4, 5, 6});

  // Act
  const GFMatrix selected = matrix.select_columns({2, 0, 2});

  // Assert
  ASSERT_EQ(selected, GFMatrix(field, 2, 3, {3, 1, 3, 6, 4, 6}));
}

TEST(GFMatrixTest, SelectingAColumnThatDoesNotExistThrows) {
  // Arrange
  const GFMatrix matrix(GaloisField(3), 2, 3, {1, 2, 3, 4, 5, 6});

  // Act and assert
  ASSERT_THROW(matrix.select_columns({0, 3}), std::out_of_range);
}

TEST(GFMatrixTest, OnlyMatricesOfFullRankHaveAnInverse) {
  const GaloisField field(3);
  std::mt19937 rng(2);
  int inverted = 0;
  for (int trial = 0; trial < 100; ++trial) {
    // Arrange
    const GFMatrix square(field, 5, 5, random_symbols(rng, 25, 8));

    // Act and assert
    if (square.rank() == 5) {
      ASSERT_EQ(square * square.inverse(), GFMatrix::identity(field, 5));
      ++inverted;
    } else {
      ASSERT_THROW(square.inverse(), std::domain_error);
    }
  }
  ASSERT_GT(inverted, 50);
}

TEST(GFMatrixTest, NullSpaceIsOrthogonalAndComplete) {
  const GaloisField field(3);
  std::mt19937 rng(2);
  for (int trial = 0; trial < 100; ++trial) {
    // Arrange
    const GFMatrix wide(field, 3, 8, random_symbols(rng, 24, 8));

    // Act
    const GFMatrix kernel = wide.null_space();

    // Assert
    ASSERT_EQ(kernel.rows() + wide.rank(), 8);
    ASSERT_EQ(kernel.rank(), kernel.rows());
    ASSERT_TRUE((wide * kernel.transpose()).is_zero());
  }
}
