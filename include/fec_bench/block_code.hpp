#pragma once

#include <memory>
#include <span>
#include <string>
#include <vector>

#include "fec_bench/galois_field.hpp"

namespace fec_bench {

struct DecodeResult {
  std::vector<Symbol> message;
  std::vector<Symbol> codeword;
  int corrected = 0;     ///< Symbols changed by the decoder.
  bool success = false;  ///< False when the decoder detected an uncorrectable word.
};

/// An (n, k) block code over GF(2^m). Binary codes use GF(2).
///
/// Codewords are written highest-degree coefficient first and, for systematic
/// codes, message first and parity last. All methods are safe to call
/// concurrently.
class BlockCode {
 public:
  virtual ~BlockCode() = default;
  BlockCode(const BlockCode&) = delete;
  BlockCode& operator=(const BlockCode&) = delete;

  int n() const noexcept { return length_; }

  int k() const noexcept { return dimension_; }

  double rate() const noexcept { return static_cast<double>(dimension_) / length_; }

  const GaloisField& field() const noexcept { return field_; }  ///< Symbol alphabet.

  int bits_per_symbol() const noexcept { return field_.m(); }

  virtual std::string name() const = 0;
  virtual std::vector<Symbol> encode(std::span<const Symbol> message) const = 0;

  /// Hard-decision decoding. On failure the received word is returned as is.
  virtual DecodeResult decode(std::span<const Symbol> received) const = 0;

  /// Decoding from n * bits_per_symbol LLRs, log(P(b=0)/P(b=1)), MSB first.
  /// Hard-decision codes slice the sign; soft decoders override this.
  virtual DecodeResult decode_llr(std::span<const double> llr) const;

 protected:
  BlockCode(GaloisField field, int length, int dimension);
  void check_word(std::span<const Symbol> word, int expected, const char* what) const;

 private:
  GaloisField field_;
  int length_, dimension_;
};

/// Symbols to bits and back, most significant bit first.
std::vector<Symbol> symbols_to_bits(std::span<const Symbol> symbols, int bits_per_symbol);
std::vector<Symbol> bits_to_symbols(std::span<const Symbol> bits, int bits_per_symbol);

}  // namespace fec_bench
