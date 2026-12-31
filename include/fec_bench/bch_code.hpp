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
/// Every correction is checked against the syndromes, and the corrected word against the
/// parity-check matrix, before it is accepted.
class BCHCode : public CyclicCode {
 public:
  /// Makes a binary BCH code.
  ///
  /// The locator field is GF(2^M), M being the order of 2 modulo the codeword length.
  /// The code is primitive if that length is 2^M - 1.
  ///
  /// @param codeword_length Bits per codeword, odd and at least 3.
  /// @param correctable_errors Number of errors to correct, t. The designed distance
  ///     is 2t+1.
  /// @param primitive_poly Bit mask of the primitive polynomial of the locator field.
  ///     Zero selects the default.
  /// @param first_root Exponent b of the first of the consecutive roots.
  /// @throws std::invalid_argument If the length needs a field above GF(2^16), no
  ///     message bits are left, or another argument is out of range.
  BCHCode(int codeword_length, int correctable_errors, std::uint32_t primitive_poly = 0,
          int first_root = 1);

  /// Makes a binary BCH code from its generator polynomial.
  ///
  /// The first root and the designed distance come from the longest run of
  /// consecutive roots of the polynomial. They depend on the primitive polynomial: with
  /// another one than the code was designed with, correctable_errors() can be lower.
  ///
  /// @param codeword_length Bits per codeword, odd and at least 3.
  /// @param generator Generator polynomial over GF(2).
  /// @param primitive_poly Bit mask of the primitive polynomial of the locator field.
  ///     Zero selects the default.
  /// @return The code.
  /// @throws std::invalid_argument If the polynomial is not over GF(2), does not
  ///     generate a cyclic code of that length, or has no roots to use.
  static std::shared_ptr<BCHCode> from_generator_poly(int codeword_length, const GFPoly& generator,
                                                      std::uint32_t primitive_poly = 0);

  /// Short name, such as "BCH(255,239,t=2)".
  std::string name() const override;

  /// Corrects up to correctable_errors() errors.
  ///
  /// @param received The codeword_length() received symbols.
  /// @return The message and the corrected codeword. If decoding fails, `success` is
  ///     false and the received word comes back unchanged.
  /// @throws std::invalid_argument If the length is wrong or a symbol is not in the
  ///     field.
  DecodeResult decode(std::span<const Symbol> received) const override;

  /// Field that contains the roots of g(x) and the error locators.
  const GaloisField& locator_field() const noexcept { return locator_; }

  /// Designed distance, delta. The minimum distance can be larger.
  int designed_distance() const noexcept { return distance_; }

  /// Exponent b of the first of the consecutive roots.
  int first_root() const noexcept { return first_root_; }

  /// Errors that the designed distance guarantees, (delta - 1) / 2.
  int correctable_errors() const override { return (distance_ - 1) / 2; }

  // The decoder steps, public so they can be studied and tested on their own.

  /// Syndromes S_j = r(beta^(b+j)) for j = 0, ..., delta-2.
  ///
  /// @param received The received word r. It is not checked.
  /// @return The delta-1 syndromes, in the locator field.
  std::vector<Symbol> power_sums(std::span<const Symbol> received) const;

  /// Finds the error-locator polynomial with the Berlekamp-Massey algorithm.
  ///
  /// @param field Field of the syndromes.
  /// @param syndromes Consecutive syndromes, as given by power_sums().
  /// @return The shortest Lambda(x) with Lambda(0) = 1 that generates the syndromes,
  ///     and its register length L.
  static std::pair<GFPoly, int> berlekamp_massey(const GaloisField& field,
                                                 std::span<const Symbol> syndromes);

  /// Finds the error positions by trying every power of beta.
  ///
  /// @param lambda Error-locator polynomial.
  /// @return The degrees i in [0, n) with Lambda(beta^-i) = 0. Degree i is the symbol
  ///     at index n-1-i.
  std::vector<int> chien_search(const GFPoly& lambda) const;

 protected:
  /// For derived classes, which already know g(x).
  ///
  /// @param codeword_length Symbols per codeword.
  /// @param generator Generator polynomial, as given by make_generator().
  /// @param locator Field of the roots.
  /// @param first_root Exponent b of the first of the consecutive roots.
  /// @param distance Designed distance.
  BCHCode(int codeword_length, const GFPoly& generator, GaloisField locator, int first_root,
          int distance);

  /// Generator polynomial with the given consecutive roots.
  ///
  /// @param symbols Symbol alphabet: GF(2) or the locator field.
  /// @param locator Field of the roots.
  /// @param codeword_length Symbols per codeword, a divisor of the order of the
  ///     multiplicative group of the locator field.
  /// @param first_root Exponent b of the first root.
  /// @param distance Designed distance. There are distance - 1 consecutive roots.
  /// @return The product of the distinct minimal polynomials of the roots.
  /// @throws std::invalid_argument If an argument is out of range or no message
  ///     symbols are left.
  static GFPoly make_generator(const GaloisField& symbols, const GaloisField& locator,
                               int codeword_length, int first_root, int distance);

  /// Values of the errors at the located positions.
  ///
  /// @param syndromes Syndromes of the received word.
  /// @param lambda Error-locator polynomial.
  /// @param degrees Degrees found by chien_search().
  /// @return One value for each degree. All ones for a binary code.
  virtual std::vector<Symbol> error_values(std::span<const Symbol> syndromes, const GFPoly& lambda,
                                           const std::vector<int>& degrees) const;

  /// Power of beta, the root of unity of order n.
  ///
  /// @param exponent Exponent of any sign.
  /// @return beta^exponent.
  Symbol beta_pow(std::int64_t exponent) const noexcept { return locator_.exp(exponent * step_); }

 private:
  GaloisField locator_;
  int first_root_, distance_;
  std::int64_t step_;  // beta = alpha^step
};

}  // namespace fec_bench
