#include <catch2/catch_test_macros.hpp>
#include <random>

#include "fec_bench/gf_matrix.hpp"
#include "fec_bench/gf_poly.hpp"

using namespace fec_bench;

TEST_CASE("every default polynomial is primitive") {
  for (int m = 1; m <= 16; ++m) {
    const GaloisField gf(m);
    REQUIRE(gf.order() == (1u << m));
    if (m > 1) REQUIRE(gf.alpha().multiplicative_order() == static_cast<int>(gf.order()) - 1);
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
  const GaloisField gf(4);
  for (Symbol a = 0; a < 16; ++a)
    for (Symbol b = 0; b < 16; ++b) {
      REQUIRE(gf.mul(a, b) == gf.mul(b, a));
      if (b) REQUIRE(gf.mul(gf.div(a, b), b) == a);
      for (Symbol c = 0; c < 16; ++c) {
        REQUIRE(gf.mul(a, gf.mul(b, c)) == gf.mul(gf.mul(a, b), c));
        REQUIRE(gf.mul(a, b ^ c) == (gf.mul(a, b) ^ gf.mul(a, c)));
      }
    }
}

TEST_CASE("element operators, powers and logs") {
  const GaloisField gf(8, 0x11D);
  const GFElement a = gf.alpha();
  REQUIRE(a.pow(8).value() == 0x1D);
  REQUIRE(a.pow(255) == gf(1));
  REQUIRE(a.pow(-1) * a == gf(1));
  REQUIRE(gf(0).pow(0) == gf(1));
  for (std::uint32_t v = 1; v < 256; ++v) REQUIRE(a.pow(gf(v).log()) == gf(v));
  REQUIRE_THROWS_AS(gf(0).log(), std::domain_error);
  REQUIRE_THROWS_AS(gf(0).inv(), std::domain_error);
  REQUIRE_THROWS_AS(gf(256), std::invalid_argument);
  REQUIRE_THROWS_AS(gf(1) + GaloisField(4)(1), std::invalid_argument);
}

TEST_CASE("polynomial division, gcd and derivative") {
  const GaloisField gf(5);
  std::mt19937 rng(1);
  const auto random_poly = [&](int terms) {
    std::vector<Symbol> c;
    for (int i = 0; i < terms; ++i) c.push_back(static_cast<Symbol>(rng() % 32));
    return GFPoly(gf, c);
  };
  for (int i = 0; i < 200; ++i) {
    const GFPoly a = random_poly(12), b = random_poly(5), c = random_poly(4);
    if (b.is_zero()) continue;
    const auto [q, r] = a.divmod(b);
    REQUIRE(q * b + r == a);
    REQUIRE(r.degree() < b.degree());
    REQUIRE((a * c).derivative() == a.derivative() * c + a * c.derivative());
    if (!c.is_zero()) REQUIRE((gcd(a * c, b * c) % c).is_zero());
  }
}

TEST_CASE("minimal polynomials in GF(16)") {
  const GaloisField gf(4);
  REQUIRE(minimal_polynomial(gf.alpha()) == GFPoly::from_binary(0b10011));
  REQUIRE(minimal_polynomial(gf.alpha().pow(3)) == GFPoly::from_binary(0b11111));
  REQUIRE(minimal_polynomial(gf.alpha().pow(5)) == GFPoly::from_binary(0b111));
  REQUIRE(minimal_polynomial(gf.alpha().pow(7)) == GFPoly::from_binary(0b11001));
  REQUIRE(minimal_polynomial(gf(1)) == GFPoly::from_binary(0b11));
  REQUIRE(minimal_polynomial(gf(0)) == GFPoly::from_binary(0b10));
}

TEST_CASE("matrix inverse, rank and null space") {
  const GaloisField gf(3);
  std::mt19937 rng(2);
  int inverted = 0;
  for (int i = 0; i < 100; ++i) {
    std::vector<Symbol> d(25), e(24);
    for (Symbol& x : d) x = static_cast<Symbol>(rng() % 8);
    for (Symbol& x : e) x = static_cast<Symbol>(rng() % 8);
    const GFMatrix a(gf, 5, 5, d), b(gf, 3, 8, e);
    if (a.rank() == 5) {
      REQUIRE(a * a.inverse() == GFMatrix::identity(gf, 5));
      ++inverted;
    } else {
      REQUIRE_THROWS_AS(a.inverse(), std::domain_error);
    }
    const GFMatrix ns = b.null_space();
    REQUIRE(ns.rows() + b.rank() == 8);
    REQUIRE(ns.rank() == ns.rows());
    REQUIRE((b * ns.transpose()).is_zero());
  }
  REQUIRE(inverted > 50);
}
