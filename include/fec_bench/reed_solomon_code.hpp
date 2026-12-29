#pragma once

#include "fec_bench/bch_code.hpp"

namespace fec_bench {

/// Reed-Solomon code (n, k) over GF(2^m), with n dividing 2^m - 1.
///
/// g(x) = (x - beta^b)(x - beta^(b+1))...(x - beta^(b+n-k-1)), so its minimum
/// distance is n-k+1. For other lengths, wrap it in ShortenedCode.
class ReedSolomonCode : public BCHCode {
 public:
  /// Makes a Reed-Solomon code.
  ///
  /// @param codeword_length Symbols per codeword, n, a divisor of 2^m - 1.
  /// @param message_length Symbols per message, k, less than codeword_length.
  /// @param field Symbol alphabet, GF(2^m).
  /// @param first_root Exponent b of the first of the n-k consecutive roots.
  /// @throws std::invalid_argument If a length is out of range or does not fit the
  ///     field.
  ReedSolomonCode(int codeword_length, int message_length, GaloisField field, int first_root = 1);

  /// Makes a Reed-Solomon code over the default field of its length, with b = 1.
  ///
  /// @param codeword_length Symbols per codeword, equal to 2^m - 1 for some m.
  /// @param message_length Symbols per message, less than codeword_length.
  /// @throws std::invalid_argument If a length is out of range or codeword_length is
  ///     not 2^m - 1.
  ReedSolomonCode(int codeword_length, int message_length);

  /// Short name, such as "RS(255,239)".
  std::string name() const override;

 protected:
  /// Values of the errors at the located positions, by Forney's algorithm.
  ///
  /// @param syndromes Syndromes of the received word.
  /// @param lambda Error-locator polynomial.
  /// @param degrees Degrees found by chien_search().
  /// @return One value for each degree.
  std::vector<Symbol> error_values(std::span<const Symbol> syndromes, const GFPoly& lambda,
                                   const std::vector<int>& degrees) const override;
};

}  // namespace fec_bench
