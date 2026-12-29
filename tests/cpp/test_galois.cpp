#include <catch2/catch_test_macros.hpp>
#include <random>

#include "fec_bench/gf_matrix.hpp"
#include "fec_bench/gf_poly.hpp"

using namespace fec_bench;

TEST_CASE("every default polynomial is primitive") {
  for (int degree = 1; degree <= 16; ++degree) {
    const GaloisField field(degree);
    REQUIRE(field.order() == (1u << degree));
    if (degree > 1) {
      REQUIRE(field.alpha().multiplicative_order() == static_cast<int>(field.order()) - 1);
    }
  }
}

TEST_CASE("bad field definitions are rejected") {
  REQUIRE_THROWS_AS(GaloisField(8, 0x11B), std::invalid_argument);  // irreducible, not primitive
  REQUIRE_THROWS_AS(GaloisField(4, 0x1F), std::invalid_argument);   // irreducible, not primitive
  REQUIRE_THROWS_AS(GaloisField(4, 0x11), std::invalid_argument);   // (x+1)^4
  REQUIRE_THROWS_AS(GaloisField(4, 0x12), std::invalid_argument);   // divisible by x
  REQUIRE_THROWS_AS(GaloisField(4, 0x25), std::invalid_argument);   // wrong degree
  REQUIRE_THROWS_AS(GaloisField(0), std::invalid_argument);
  REQUIRE_THROWS_AS(GaloisField(17), std::invalid_argument);
}

TEST_CASE("field axioms hold exhaustively in GF(16)") {
  const GaloisField field(4);
  for (Symbol first = 0; first < 16; ++first) {
    for (Symbol second = 0; second < 16; ++second) {
      REQUIRE(field.mul(first, second) == field.mul(second, first));
      if (second) {
        REQUIRE(field.mul(field.div(first, second), second) == first);
      }
      for (Symbol third = 0; third < 16; ++third) {
        REQUIRE(field.mul(first, field.mul(second, third)) ==
                field.mul(field.mul(first, second), third));
        REQUIRE(field.mul(first, second ^ third) ==
                (field.mul(first, second) ^ field.mul(first, third)));
      }
    }
  }
}

TEST_CASE("element operators, powers and logs") {
  const GaloisField field(8, 0x11D);
  const GFElement alpha = field.alpha();
  REQUIRE(alpha.pow(8).value() == 0x1D);
  REQUIRE(alpha.pow(255) == field(1));
  REQUIRE(alpha.pow(-1) * alpha == field(1));
  REQUIRE(field(0).pow(0) == field(1));
  for (std::uint32_t value = 1; value < 256; ++value) {
    REQUIRE(alpha.pow(field(value).log()) == field(value));
  }
  REQUIRE_THROWS_AS(field(0).log(), std::domain_error);
  REQUIRE_THROWS_AS(field(0).inv(), std::domain_error);
  REQUIRE_THROWS_AS(field(256), std::invalid_argument);
  REQUIRE_THROWS_AS(field(1) + GaloisField(4)(1), std::invalid_argument);
}

TEST_CASE("polynomial division, gcd and derivative") {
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
    REQUIRE(quotient * second + remainder == first);
    REQUIRE(remainder.degree() < second.degree());
    REQUIRE((first * third).derivative() ==
            first.derivative() * third + first * third.derivative());
    if (!third.is_zero()) {
      REQUIRE((gcd(first * third, second * third) % third).is_zero());
    }
  }
}

TEST_CASE("minimal polynomials in GF(16)") {
  const GaloisField field(4);
  REQUIRE(minimal_polynomial(field.alpha()) == GFPoly::from_binary(0b10011));
  REQUIRE(minimal_polynomial(field.alpha().pow(3)) == GFPoly::from_binary(0b11111));
  REQUIRE(minimal_polynomial(field.alpha().pow(5)) == GFPoly::from_binary(0b111));
  REQUIRE(minimal_polynomial(field.alpha().pow(7)) == GFPoly::from_binary(0b11001));
  REQUIRE(minimal_polynomial(field(1)) == GFPoly::from_binary(0b11));
  REQUIRE(minimal_polynomial(field(0)) == GFPoly::from_binary(0b10));
}

TEST_CASE("matrix inverse, rank and null space") {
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
      REQUIRE(square * square.inverse() == GFMatrix::identity(field, 5));
      ++inverted;
    } else {
      REQUIRE_THROWS_AS(square.inverse(), std::domain_error);
    }
    const GFMatrix kernel = wide.null_space();
    REQUIRE(kernel.rows() + wide.rank() == 8);
    REQUIRE(kernel.rank() == kernel.rows());
    REQUIRE((wide * kernel.transpose()).is_zero());
  }
  REQUIRE(inverted > 50);
}
