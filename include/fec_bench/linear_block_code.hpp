#pragma once

#include <cstdint>
#include <memory>
#include <mutex>
#include <optional>

#include "fec_bench/block_code.hpp"
#include "fec_bench/gf_matrix.hpp"

namespace fec_bench {

/// A linear code given by a generator matrix G or a parity-check matrix H.
///
/// Its decoder is syndrome (coset-leader) decoding, which finds a closest
/// codeword. The table has q^(n-k) entries, so it is limited to
/// (n-k) * bits_per_symbol <= 20. Structured codes override decode().
class LinearBlockCode : public BlockCode {
 public:
  explicit LinearBlockCode(GFMatrix generator);
  /// Builds the code {c : H c^T = 0}. Dependent rows of H are dropped.
  static std::shared_ptr<LinearBlockCode> from_parity_check(const GFMatrix& parity_check);

  std::string name() const override;

  const GFMatrix& generator_matrix() const;     ///< G, k x n. Built on first use.
  const GFMatrix& parity_check_matrix() const;  ///< H, (n-k) x n. Built on first use.

  bool is_systematic() const noexcept { return systematic_; }

  std::vector<Symbol> encode(std::span<const Symbol> message) const override;  ///< c = u G
  DecodeResult decode(std::span<const Symbol> received) const override;
  std::vector<Symbol> syndrome(std::span<const Symbol> received) const;  ///< s = H r^T
  bool is_codeword(std::span<const Symbol> word) const;
  std::vector<Symbol> extract_message(std::span<const Symbol> codeword) const;

  /// Minimum distance by enumerating all codewords; k * bits_per_symbol <= 20.
  int minimum_distance() const;
  /// Guaranteed number of correctable symbol errors.
  virtual int correctable_errors() const;

 protected:
  /// For structured, systematic codes that build their matrices on demand.
  LinearBlockCode(GaloisField field, int codeword_length, int message_length);
  virtual GFMatrix build_generator_matrix() const;
  virtual GFMatrix build_parity_check_matrix() const;
  DecodeResult failure(std::span<const Symbol> received) const;

 private:
  struct Coset {            // one step of the walk from a syndrome back to 0
    std::int32_t position;  // -1: not reached yet
    Symbol value;
    std::uint32_t parent;
  };

  void build_coset_table() const;
  std::uint32_t pack(std::span<const Symbol> syndrome) const;

  bool systematic_ = true;
  std::vector<std::size_t> info_set_;         // non-systematic: k independent columns of G
  std::optional<GFMatrix> info_set_inverse_;  // and the inverse of that submatrix

  mutable std::once_flag generator_once_, parity_check_once_, coset_once_;
  mutable std::optional<GFMatrix> generator_, parity_check_;
  mutable std::vector<Coset> cosets_;
};

}  // namespace fec_bench
