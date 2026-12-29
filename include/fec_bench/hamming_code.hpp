#pragma once

#include "fec_bench/linear_block_code.hpp"

namespace fec_bench {

/// Binary Hamming code (2^r - 1, 2^r - 1 - r), r >= 2, distance 3.
///
/// The column of H for degree i is a^i in GF(2^r), written as r bits, so the
/// syndrome is a field element whose logarithm is the error position.
class HammingCode : public LinearBlockCode {
 public:
  /// Makes the code of length 2^parity_bits - 1.
  ///
  /// @param parity_bits Number of parity bits, from 2 to 16.
  /// @param primitive_poly Bit mask of the primitive polynomial of degree parity_bits
  ///     that orders the columns of H. Zero selects the default.
  /// @throws std::invalid_argument If parity_bits is out of range or the polynomial is
  ///     not primitive.
  explicit HammingCode(int parity_bits, std::uint32_t primitive_poly = 0);

  /// Short name, such as "Hamming(7,4)".
  std::string name() const override;

  /// Appends the parity bits, computed from the logarithms of the columns.
  ///
  /// @param message The message_length() bits to encode.
  /// @return The codeword, with codeword_length() bits.
  /// @throws std::invalid_argument If the length is wrong or a value is not a bit.
  std::vector<Symbol> encode(std::span<const Symbol> message) const override;

  /// Corrects at most one error, at the position the syndrome points to.
  ///
  /// The code is perfect, so every word is at distance 0 or 1 from a codeword and
  /// decoding always succeeds.
  ///
  /// @param received The codeword_length() received bits.
  /// @return The message, the codeword and the number of corrected bits.
  /// @throws std::invalid_argument If the length is wrong or a value is not a bit.
  DecodeResult decode(std::span<const Symbol> received) const override;

  /// Number of parity bits.
  int parity_bits() const noexcept { return locator_.degree(); }

  /// Always one error.
  int correctable_errors() const override { return 1; }

 protected:
  GFMatrix build_parity_check_matrix() const override;

 private:
  /// Sum of a^degree over the ones of `bits`, whose first entry has degree n-1.
  Symbol locator_sum(std::span<const Symbol> bits) const;
  GaloisField locator_;
};

}  // namespace fec_bench
