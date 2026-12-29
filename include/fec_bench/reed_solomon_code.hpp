#pragma once

#include "fec_bench/bch_code.hpp"

namespace fec_bench {

/// Reed-Solomon code (n, k) over GF(2^m), with n dividing 2^m - 1.
///
/// g(x) = (x - beta^b)(x - beta^(b+1))...(x - beta^(b+n-k-1)), so its minimum
/// distance is n-k+1. For other lengths, wrap it in ShortenedCode.
class ReedSolomonCode : public BCHCode {
 public:
  ReedSolomonCode(int n, int k, GaloisField field, int b = 1);
  /// Uses the default field with 2^m - 1 = n.
  ReedSolomonCode(int n, int k);

  std::string name() const override;

 protected:
  /// Forney's algorithm.
  std::vector<Symbol> error_values(std::span<const Symbol> syndromes, const GFPoly& lambda,
                                   const std::vector<int>& degrees) const override;
};

}  // namespace fec_bench
