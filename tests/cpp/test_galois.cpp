#include <gtest/gtest.h>

#include <random>

#include "fec_bench/gf_matrix.hpp"
#include "fec_bench/gf_poly.hpp"

using namespace fec_bench;

TEST(GaloisFieldTest, EveryDefaultPolynomialIsPrimitive) {
  for (int degree = 1; degree <= 16; ++degree) {
    const GaloisField field(degree);
    ASSERT_EQ(field.order(), (1u << degree));
    if (degree > 1) {
      ASSERT_EQ(field.alpha().multiplicative_order(), static_cast<int>(field.order()) - 1);
    }
  }
}

TEST(GaloisFieldTest, RejectsBadDefinitions) {
  ASSERT_THROW(GaloisField(8, 0x11B), std::invalid_argument);  // irreducible, not primitive
  ASSERT_THROW(GaloisField(4, 0x1F), std::invalid_argument);   // irreducible, not primitive
  ASSERT_THROW(GaloisField(4, 0x11), std::invalid_argument);   // (x+1)^4
  ASSERT_THROW(GaloisField(4, 0x12), std::invalid_argument);   // divisible by x
  ASSERT_THROW(GaloisField(4, 0x25), std::invalid_argument);   // wrong degree
  ASSERT_THROW(GaloisField(0), std::invalid_argument);
  ASSERT_THROW(GaloisField(17), std::invalid_argument);
}

TEST(GaloisFieldTest, AxiomsHoldExhaustivelyInGF16) {
  const GaloisField field(4);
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

TEST(GaloisFieldTest, ElementOperatorsPowersAndLogs) {
  const GaloisField field(8, 0x11D);
  const GFElement alpha = field.alpha();
  ASSERT_EQ(alpha.pow(8).value(), 0x1D);
  ASSERT_EQ(alpha.pow(255), field(1));
  ASSERT_EQ(alpha.pow(-1) * alpha, field(1));
  ASSERT_EQ(field(0).pow(0), field(1));
  for (std::uint32_t value = 1; value < 256; ++value) {
    ASSERT_EQ(alpha.pow(field(value).log()), field(value));
  }
  ASSERT_THROW(field(0).log(), std::domain_error);
  ASSERT_THROW(field(0).inv(), std::domain_error);
  ASSERT_THROW(field(256), std::invalid_argument);
  ASSERT_THROW(field(1) + GaloisField(4)(1), std::invalid_argument);
}

TEST(GFPolyTest, DivisionGcdAndDerivative) {
  const GaloisField field(5);
  std::mt19937 rng(1);
  const auto random_poly = [&](int terms) {
    std::vector<Symbol> coeffs;
    for (int index = 0; index < terms; ++index) {
      coeffs.push_back(static_cast<Symbol>(rng() % 32));
    }
    return GFPoly(field, coeffs);
  };
  for (int index = 0; index < 200; ++index) {
    const GFPoly first = random_poly(12);
    const GFPoly second = random_poly(5);
    const GFPoly third = random_poly(4);
    if (second.is_zero()) {
      continue;
    }
    const auto [quotient, remainder] = first.divmod(second);
    ASSERT_EQ(quotient * second + remainder, first);
    ASSERT_LT(remainder.degree(), second.degree());
    ASSERT_EQ((first * third).derivative(),
              first.derivative() * third + first * third.derivative());
    if (!third.is_zero()) {
      ASSERT_TRUE((gcd(first * third, second * third) % third).is_zero());
    }
  }
}

TEST(GFPolyTest, MinimalPolynomialsInGF16) {
  const GaloisField field(4);
  ASSERT_EQ(minimal_polynomial(field.alpha()), GFPoly::from_binary(0b10011));
  ASSERT_EQ(minimal_polynomial(field.alpha().pow(3)), GFPoly::from_binary(0b11111));
  ASSERT_EQ(minimal_polynomial(field.alpha().pow(5)), GFPoly::from_binary(0b111));
  ASSERT_EQ(minimal_polynomial(field.alpha().pow(7)), GFPoly::from_binary(0b11001));
  ASSERT_EQ(minimal_polynomial(field(1)), GFPoly::from_binary(0b11));
  ASSERT_EQ(minimal_polynomial(field(0)), GFPoly::from_binary(0b10));
}

TEST(GFMatrixTest, InverseRankAndNullSpace) {
  const GaloisField field(3);
  std::mt19937 rng(2);
  int inverted = 0;
  for (int index = 0; index < 100; ++index) {
    std::vector<Symbol> square_data(25);
    std::vector<Symbol> wide_data(24);
    for (Symbol& entry : square_data) {
      entry = static_cast<Symbol>(rng() % 8);
    }
    for (Symbol& entry : wide_data) {
      entry = static_cast<Symbol>(rng() % 8);
    }
    const GFMatrix square(field, 5, 5, square_data);
    const GFMatrix wide(field, 3, 8, wide_data);
    if (square.rank() == 5) {
      ASSERT_EQ(square * square.inverse(), GFMatrix::identity(field, 5));
      ++inverted;
    } else {
      ASSERT_THROW(square.inverse(), std::domain_error);
    }
    const GFMatrix kernel = wide.null_space();
    ASSERT_EQ(kernel.rows() + wide.rank(), 8);
    ASSERT_EQ(kernel.rank(), kernel.rows());
    ASSERT_TRUE((wide * kernel.transpose()).is_zero());
  }
  ASSERT_GT(inverted, 50);
}
