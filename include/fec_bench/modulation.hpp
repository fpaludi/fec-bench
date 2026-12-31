#pragma once

#include <complex>
#include <span>
#include <string>
#include <vector>

#include "fec_bench/galois_field.hpp"

namespace fec_bench {

/// A baseband sample, I + jQ.
using Complex = std::complex<double>;

/// How to compute LLRs.
enum class LlrMethod {
  Exact,   ///< log of the sum of exponentials over each bit hypothesis
  MaxLog,  ///< keeps only the nearest point of each hypothesis
};

/// Maps groups of bits to complex symbols with unit average energy, and back.
class Modulation {
 public:
  virtual ~Modulation() = default;

  /// Short name, such as "QPSK".
  virtual std::string name() const = 0;

  /// Bits per modulation symbol.
  virtual int bits_per_symbol() const = 0;

  /// Maps bits to symbols.
  ///
  /// @param bits Bits to send, a multiple of bits_per_symbol().
  /// @return The complex symbols, with unit average energy.
  /// @throws std::invalid_argument If the number of bits is wrong or a value is not 0
  ///     or 1.
  virtual std::vector<Complex> modulate(std::span<const Symbol> bits) const = 0;

  /// Decides the bits of the nearest constellation point.
  ///
  /// @param received Received symbols.
  /// @return The bits, bits_per_symbol() for each symbol.
  virtual std::vector<Symbol> demodulate_hard(std::span<const Complex> received) const = 0;

  /// Computes the LLR of each bit, for equally likely bits.
  ///
  /// @param received Received symbols.
  /// @param noise_variance Total noise variance over I and Q, N0 = E|noise|^2.
  /// @param method Exact or max-log.
  /// @return log(P(b=0|y) / P(b=1|y)) for each bit, so positive means 0.
  /// @throws std::invalid_argument If noise_variance is not positive.
  virtual std::vector<double> demodulate_llr(std::span<const Complex> received,
                                             double noise_variance, LlrMethod method) const = 0;

  /// Constellation points indexed by label, the first bit being the MSB.
  std::vector<Complex> constellation() const;
};

/// Square QAM made of two independent Gray-mapped PAMs. The first half of the
/// bits of a symbol selects I and the second half selects Q; all-zero bits give
/// the most positive level.
class SquareQam : public Modulation {
 public:
  /// Makes a square constellation of 4^bits_per_axis points.
  ///
  /// @param bits_per_axis Bits carried by each of I and Q, from 1 to 5.
  /// @throws std::invalid_argument If bits_per_axis is out of range.
  explicit SquareQam(int bits_per_axis);

  std::string name() const override;

  int bits_per_symbol() const override { return 2 * bits_per_axis_; }

  std::vector<Complex> modulate(std::span<const Symbol> bits) const override;
  std::vector<Symbol> demodulate_hard(std::span<const Complex> received) const override;
  std::vector<double> demodulate_llr(std::span<const Complex> received, double noise_variance,
                                     LlrMethod method) const override;

 private:
  void axis_llr(double sample, double noise_variance, LlrMethod method, double* out) const;
  int bits_per_axis_;
  double scale_;                    // half the distance between neighbouring levels
  std::vector<double> levels_;      // amplitude by Gray label
  std::vector<double> thresholds_;  // halfway between neighbouring levels, from the top down
};

/// Gray-mapped QPSK, 2 bits per symbol.
class Qpsk : public SquareQam {
 public:
  Qpsk() : SquareQam(1) {}
};

/// Gray-mapped 16-QAM, 4 bits per symbol.
class Qam16 : public SquareQam {
 public:
  Qam16() : SquareQam(2) {}
};

}  // namespace fec_bench
