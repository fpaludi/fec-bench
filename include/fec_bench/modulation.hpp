#pragma once

#include <complex>
#include <span>
#include <string>
#include <vector>

#include "fec_bench/galois_field.hpp"

namespace fec_bench {

using Complex = std::complex<double>;

enum class LlrMethod {
  Exact,   ///< log of the sum of exponentials over each bit hypothesis
  MaxLog,  ///< keeps only the nearest point of each hypothesis
};

/// Maps groups of bits to complex symbols with unit average energy, and back.
class Modulation {
 public:
  virtual ~Modulation() = default;
  virtual std::string name() const = 0;
  virtual int bits_per_symbol() const = 0;

  /// The bit count must be a multiple of bits_per_symbol().
  virtual std::vector<Complex> modulate(std::span<const Symbol> bits) const = 0;
  /// Nearest-point decisions.
  virtual std::vector<Symbol> demodulate_hard(std::span<const Complex> received) const = 0;
  /// LLR = log(P(b=0|y) / P(b=1|y)) for equally likely bits: positive means 0.
  /// `noise_variance` is N0, the total over I and Q: E|noise|^2.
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
  double scale_;                // half the distance between neighbouring levels
  std::vector<double> levels_;  // amplitude by Gray label
};

class Qpsk : public SquareQam {
 public:
  Qpsk() : SquareQam(1) {}
};

class Qam16 : public SquareQam {
 public:
  Qam16() : SquareQam(2) {}
};

}  // namespace fec_bench
