#pragma once

#include <memory>
#include <span>
#include <string>
#include <vector>

#include "fec_bench/galois_field.hpp"

namespace fec_bench {

/// What a decoder returns.
struct DecodeResult {
  std::vector<Symbol> message;   ///< Decoded message.
  std::vector<Symbol> codeword;  ///< Corrected codeword, or the received word on failure.
  int corrected = 0;             ///< Symbols changed by the decoder.
  bool success = false;          ///< False when the decoder detected an uncorrectable word.
  /// Syndrome H c^T of `codeword`, n-k symbols: all zero when it is a valid codeword,
  /// which may still not be the one that was sent.
  std::vector<Symbol> syndrome;
};

/// A block code over GF(2^m). Binary codes use GF(2). In formulas, n is the codeword
/// length, k the message length and t the number of correctable errors, in symbols.
///
/// Codewords are written highest-degree coefficient first and, for systematic
/// codes, message first and parity last. All methods are safe to call
/// concurrently.
class BlockCode {
 public:
  virtual ~BlockCode() = default;
  BlockCode(const BlockCode&) = delete;
  BlockCode& operator=(const BlockCode&) = delete;

  /// Symbols per codeword, n.
  int codeword_length() const noexcept { return codeword_length_; }

  /// Symbols per message, k.
  int message_length() const noexcept { return message_length_; }

  /// Code rate, k / n.
  double rate() const noexcept { return static_cast<double>(message_length_) / codeword_length_; }

  /// Symbol alphabet.
  const GaloisField& field() const noexcept { return field_; }

  /// Bits per code symbol: 1 for binary codes.
  int bits_per_symbol() const noexcept { return field_.degree(); }

  /// Short name, such as "BCH(255,239,t=2)".
  virtual std::string name() const = 0;

  /// Encodes one message.
  ///
  /// @param message The message_length() symbols to encode.
  /// @return The codeword, with codeword_length() symbols.
  /// @throws std::invalid_argument If the length is wrong or a symbol is not in the
  ///     field.
  virtual std::vector<Symbol> encode(std::span<const Symbol> message) const = 0;

  /// Decodes one word from hard decisions.
  ///
  /// @param received The codeword_length() received symbols.
  /// @return The message and the corrected codeword. If decoding fails, `success` is
  ///     false and the received word comes back unchanged.
  /// @throws std::invalid_argument If the length is wrong or a symbol is not in the
  ///     field.
  virtual DecodeResult decode(std::span<const Symbol> received) const = 0;

  /// Decodes one word from bit LLRs.
  ///
  /// Hard-decision codes use only the signs. Soft decoders override this.
  ///
  /// @param llr The codeword_length() * bits_per_symbol() values of
  ///     log(P(b=0) / P(b=1)), most significant bit of each symbol first.
  /// @return The same as decode().
  /// @throws std::invalid_argument If the length is wrong.
  virtual DecodeResult decode_llr(std::span<const double> llr) const;

 protected:
  /// Sets the parameters of the code.
  ///
  /// @param field Symbol alphabet.
  /// @param codeword_length Symbols per codeword.
  /// @param message_length Symbols per message.
  /// @throws std::invalid_argument Unless 1 <= message_length <= codeword_length.
  BlockCode(GaloisField field, int codeword_length, int message_length);

  /// Checks the input of an encoder or decoder.
  ///
  /// @param word Symbols to check.
  /// @param expected Length that the word must have.
  /// @param what Name of the word, for the error message.
  /// @throws std::invalid_argument If the length is wrong or a symbol is not in the
  ///     field.
  void check_word(std::span<const Symbol> word, int expected, const char* what) const;

 private:
  GaloisField field_;
  int codeword_length_, message_length_;
};

/// Splits symbols into bits, most significant bit first.
///
/// @param symbols Symbols to split.
/// @param bits_per_symbol Bits in each symbol, from 1 to 16.
/// @return The bits, bits_per_symbol for each symbol.
/// @throws std::invalid_argument If bits_per_symbol is out of range or a symbol
///     does not fit in it.
std::vector<Symbol> symbols_to_bits(std::span<const Symbol> symbols, int bits_per_symbol);

/// Joins bits into symbols, most significant bit first.
///
/// @param bits Bits to join, a multiple of bits_per_symbol.
/// @param bits_per_symbol Bits in each symbol, from 1 to 16.
/// @return The symbols.
/// @throws std::invalid_argument If bits_per_symbol is out of range, the number of
///     bits is not a multiple of it, or a value is not 0 or 1.
std::vector<Symbol> bits_to_symbols(std::span<const Symbol> bits, int bits_per_symbol);

}  // namespace fec_bench
