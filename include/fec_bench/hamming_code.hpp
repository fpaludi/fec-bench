#pragma once

#include "fec_bench/linear_block_code.hpp"

namespace fec_bench {

/// Binary Hamming code (2^r - 1, 2^r - 1 - r), r >= 2, distance 3.
///
/// The column of H for degree i is a^i in GF(2^r), written as r bits, so the
/// syndrome is a field element whose logarithm is the error position.
class HammingCode : public LinearBlockCode {
 public:
  explicit HammingCode(int parity_bits, std::uint32_t primitive_poly = 0);

  std::string name() const override;
  std::vector<Symbol> encode(std::span<const Symbol> message) const override;
  DecodeResult decode(std::span<const Symbol> received) const override;

  int parity_bits() const noexcept { return locator_.degree(); }

  int correctable_errors() const override { return 1; }

 protected:
  GFMatrix build_parity_check_matrix() const override;

 private:
  /// Sum of a^degree over the ones of `bits`, whose first entry has degree n-1.
  Symbol locator_sum(std::span<const Symbol> bits) const;
  GaloisField locator_;
};

}  // namespace fec_bench
