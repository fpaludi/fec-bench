#pragma once

#include "fec_bench/cyclic_code.hpp"

namespace fec_bench {

/// BCH code: g(x) is the smallest polynomial over the symbol field that has
/// the consecutive roots beta^b, ..., beta^(b+delta-2), where beta has order n
/// in the locator field.
///
/// The public constructors give binary codes. Reed-Solomon derives from this
/// class with the locator field also as symbol field.
///
/// Decoding: syndromes, Berlekamp-Massey, Chien search, then error values.
/// Every correction is checked against the syndromes before it is accepted.
class BCHCode : public CyclicCode {
 public:
  /// Binary BCH code of odd length n that corrects t errors. The locator field
  /// is GF(2^M), M being the order of 2 modulo n (n = 2^M - 1 is primitive).
  BCHCode(int codeword_length, int correctable_errors, std::uint32_t primitive_poly = 0,
          int first_root = 1);

  /// Binary BCH code from g(x). b and the designed distance come from the longest run of
  /// consecutive roots of g(x).
  static std::shared_ptr<BCHCode> from_generator_poly(int codeword_length, const GFPoly& generator,
                                                      std::uint32_t primitive_poly = 0);

  std::string name() const override;
  DecodeResult decode(std::span<const Symbol> received) const override;

  const GaloisField& locator_field() const noexcept { return locator_; }

  int designed_distance() const noexcept { return distance_; }

  int first_root() const noexcept { return first_root_; }

  int correctable_errors() const override { return (distance_ - 1) / 2; }

  // The decoder steps, public so they can be studied and tested on their own.

  /// S_j = r(beta^(b+j)) for j = 0, ..., delta-2.
  std::vector<Symbol> power_sums(std::span<const Symbol> received) const;
  /// Shortest Lambda(x) with Lambda(0) = 1 that generates the syndromes, and
  /// its register length L.
  static std::pair<GFPoly, int> berlekamp_massey(const GaloisField& field,
                                                 std::span<const Symbol> syndromes);
  /// Degrees i in [0, n) with Lambda(beta^-i) = 0.
  std::vector<int> chien_search(const GFPoly& lambda) const;

 protected:
  BCHCode(int codeword_length, const GFPoly& generator, GaloisField locator, int first_root,
          int distance);
  /// g(x) for the given roots: lcm of their minimal polynomials.
  static GFPoly make_generator(const GaloisField& symbols, const GaloisField& locator,
                               int codeword_length, int first_root, int distance);
  /// Error values for the located degrees. All ones for a binary code.
  virtual std::vector<Symbol> error_values(std::span<const Symbol> syndromes, const GFPoly& lambda,
                                           const std::vector<int>& degrees) const;

  /// beta^exponent
  Symbol beta_pow(std::int64_t exponent) const noexcept { return locator_.exp(exponent * step_); }

 private:
  GaloisField locator_;
  int first_root_, distance_;
  std::int64_t step_;  // beta = alpha^step
};

}  // namespace fec_bench
