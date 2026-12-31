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
  /// Makes a code from its generator matrix, systematic or not.
  ///
  /// @param generator Generator matrix G, with one row per message symbol.
  /// @throws std::invalid_argument If its rows are not linearly independent.
  explicit LinearBlockCode(GFMatrix generator);

  /// Makes the code {c : H c^T = 0}.
  ///
  /// @param parity_check Parity-check matrix H. Dependent rows are dropped.
  /// @return The code, systematic whenever the first k columns allow it.
  /// @throws std::invalid_argument If only the zero word satisfies every check.
  static std::shared_ptr<LinearBlockCode> from_parity_check(const GFMatrix& parity_check);

  std::string name() const override;

  /// Generator matrix G, of k rows and n columns. Built on first use.
  const GFMatrix& generator_matrix() const;

  /// Parity-check matrix H, of n-k rows and n columns. Built on first use.
  const GFMatrix& parity_check_matrix() const;

  /// True if a codeword starts with its message.
  bool is_systematic() const noexcept { return systematic_; }

  /// Encodes one message as message * G.
  ///
  /// @param message The message_length() symbols to encode.
  /// @return The codeword, with codeword_length() symbols.
  /// @throws std::invalid_argument If the length is wrong or a symbol is not in the
  ///     field.
  std::vector<Symbol> encode(std::span<const Symbol> message) const override;

  /// Finds a closest codeword, so it always succeeds.
  ///
  /// The first call builds the coset table.
  ///
  /// @param received The codeword_length() received symbols.
  /// @return The message, the codeword and the number of corrected symbols.
  /// @throws std::invalid_argument If the length is wrong, a symbol is not in the
  ///     field, or the code is too large for the table.
  DecodeResult decode(std::span<const Symbol> received) const override;

  /// Syndrome H r^T of a word r.
  ///
  /// @param received The codeword_length() received symbols.
  /// @return The n-k syndrome symbols, all zero for a codeword.
  /// @throws std::invalid_argument If the length is wrong or a symbol is not in the
  ///     field.
  std::vector<Symbol> syndrome(std::span<const Symbol> received) const;

  /// Tells whether a word belongs to the code.
  ///
  /// @param word The codeword_length() symbols to check.
  /// @return True if its syndrome is zero.
  /// @throws std::invalid_argument If the length is wrong or a symbol is not in the
  ///     field.
  bool is_codeword(std::span<const Symbol> word) const;

  /// Recovers the message from a codeword, without correcting errors.
  ///
  /// @param codeword A word of codeword_length() symbols. The length is not checked.
  /// @return The message, with message_length() symbols.
  std::vector<Symbol> extract_message(std::span<const Symbol> codeword) const;

  /// Minimum distance, by enumerating every codeword.
  ///
  /// @return The smallest number of symbols in which two codewords differ.
  /// @throws std::invalid_argument If message_length() * bits_per_symbol() > 20.
  int minimum_distance() const;

  /// Number of symbol errors that are always corrected, t.
  ///
  /// This class computes it from minimum_distance(), with the same size limit.
  /// Structured codes know it.
  ///
  /// @return The number of errors.
  virtual int correctable_errors() const;

 protected:
  /// For structured, systematic codes, which build their matrices on demand.
  ///
  /// A derived class must override at least one of the two build functions, as each
  /// default is computed from the other matrix.
  ///
  /// @param field Symbol alphabet.
  /// @param codeword_length Symbols per codeword.
  /// @param message_length Symbols per message.
  /// @throws std::invalid_argument Unless 1 <= message_length <= codeword_length.
  LinearBlockCode(GaloisField field, int codeword_length, int message_length);

  /// Builds G. Called once, by generator_matrix().
  virtual GFMatrix build_generator_matrix() const;

  /// Builds H. Called once, by parity_check_matrix().
  virtual GFMatrix build_parity_check_matrix() const;

  /// Result of a decoder, with the message and the syndrome computed from its output word.
  ///
  /// @param word The word that the decoder ends with.
  /// @param corrected Number of symbols that it changed.
  /// @param success Whether it found a codeword.
  /// @return The complete result.
  DecodeResult make_result(std::vector<Symbol> word, int corrected, bool success) const;

  /// Result of a decoder that gives up.
  ///
  /// @param received The received word.
  /// @return The word unchanged, with `success` false and no corrections.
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
