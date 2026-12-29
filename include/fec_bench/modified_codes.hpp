#pragma once

#include "fec_bench/linear_block_code.hpp"

namespace fec_bench {

/// (n-s, k-s) code: the codewords of a systematic code whose first s message
/// symbols are zero, with those symbols not transmitted.
class ShortenedCode : public LinearBlockCode {
 public:
  ShortenedCode(std::shared_ptr<const LinearBlockCode> base, int shortened_by);

  std::string name() const override;
  std::vector<Symbol> encode(std::span<const Symbol> message) const override;
  /// Fails if the base decoder places an error in a symbol that was not sent.
  DecodeResult decode(std::span<const Symbol> received) const override;

  int correctable_errors() const override { return base_->correctable_errors(); }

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
  explicit ExtendedCode(std::shared_ptr<const LinearBlockCode> base);

  std::string name() const override;
  std::vector<Symbol> encode(std::span<const Symbol> message) const override;
  DecodeResult decode(std::span<const Symbol> received) const override;

  int correctable_errors() const override { return correctable_errors_; }

  const LinearBlockCode& base() const noexcept { return *base_; }

 protected:
  GFMatrix build_generator_matrix() const override;
  GFMatrix build_parity_check_matrix() const override;

 private:
  std::shared_ptr<const LinearBlockCode> base_;
  int correctable_errors_;
};

}  // namespace fec_bench
