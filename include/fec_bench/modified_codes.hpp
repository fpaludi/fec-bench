#pragma once

#include "fec_bench/linear_block_code.hpp"

namespace fec_bench {

/// (n-s, k-s) code: the codewords of a systematic code whose first s message
/// symbols are zero, with those symbols not transmitted.
class ShortenedCode : public LinearBlockCode {
 public:
  /// Shortens a systematic code.
  ///
  /// @param base Code to shorten.
  /// @param shortened_by Number of message symbols to remove, s, less than the message
  ///     length of the base code.
  /// @throws std::invalid_argument If base is null or not systematic, or shortened_by
  ///     is out of range.
  ShortenedCode(std::shared_ptr<const LinearBlockCode> base, int shortened_by);

  /// Short name, which includes that of the base code.
  std::string name() const override;

  /// Encodes with the base code, with zeros in the removed symbols.
  ///
  /// @param message The message_length() symbols to encode.
  /// @return The codeword, with codeword_length() symbols.
  /// @throws std::invalid_argument If the length is wrong or a symbol is not in the
  ///     field.
  std::vector<Symbol> encode(std::span<const Symbol> message) const override;

  /// Decodes with the base code.
  ///
  /// It also fails if the base decoder places an error in a symbol that was not sent.
  ///
  /// @param received The codeword_length() received symbols.
  /// @return The message and the corrected codeword. If decoding fails, `success` is
  ///     false and the received word comes back unchanged.
  /// @throws std::invalid_argument If the length is wrong or a symbol is not in the
  ///     field.
  DecodeResult decode(std::span<const Symbol> received) const override;

  /// The same as the base code.
  int correctable_errors() const override { return base_->correctable_errors(); }

  /// Code that was shortened.
  const LinearBlockCode& base() const noexcept { return *base_; }

 protected:
  GFMatrix build_generator_matrix() const override;
  GFMatrix build_parity_check_matrix() const override;

 private:
  std::shared_ptr<const LinearBlockCode> base_;
  int shortened_by_;
};

/// (n+1, k) code: a systematic code plus one symbol that makes the sum of all
/// symbols zero. If the base code has odd distance 2t+1 and is binary, the
/// distance becomes 2t+2: it corrects t errors and detects t+1.
class ExtendedCode : public LinearBlockCode {
 public:
  /// Extends a systematic code.
  ///
  /// @param base Code to extend.
  /// @throws std::invalid_argument If base is null or not systematic.
  explicit ExtendedCode(std::shared_ptr<const LinearBlockCode> base);

  /// Short name, which includes that of the base code.
  std::string name() const override;

  /// Encodes with the base code and appends the parity symbol.
  ///
  /// @param message The message_length() symbols to encode.
  /// @return The codeword, with codeword_length() symbols.
  /// @throws std::invalid_argument If the length is wrong or a symbol is not in the
  ///     field.
  std::vector<Symbol> encode(std::span<const Symbol> message) const override;

  /// Decodes with the base code, then checks the parity symbol.
  ///
  /// It fails if the total number of corrections, parity symbol included, is more than
  /// correctable_errors().
  ///
  /// @param received The codeword_length() received symbols.
  /// @return The message and the corrected codeword. If decoding fails, `success` is
  ///     false and the received word comes back unchanged.
  /// @throws std::invalid_argument If the length is wrong or a symbol is not in the
  ///     field.
  DecodeResult decode(std::span<const Symbol> received) const override;

  /// The same as the base code.
  int correctable_errors() const override { return correctable_errors_; }

  /// Code that was extended.
  const LinearBlockCode& base() const noexcept { return *base_; }

 protected:
  GFMatrix build_generator_matrix() const override;
  GFMatrix build_parity_check_matrix() const override;

 private:
  std::shared_ptr<const LinearBlockCode> base_;
  int correctable_errors_;
};

}  // namespace fec_bench
