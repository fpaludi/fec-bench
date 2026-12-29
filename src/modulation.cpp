#include "fec_bench/modulation.hpp"

#include <algorithm>
#include <cmath>
#include <limits>
#include <stdexcept>

namespace fec_bench {

std::vector<Complex> Modulation::constellation() const {
  std::vector<Symbol> bits;
  for (int label = 0; label < (1 << bits_per_symbol()); ++label)
    for (int b = bits_per_symbol() - 1; b >= 0; --b) bits.push_back((label >> b) & 1);
  return modulate(bits);
}

SquareQam::SquareQam(int bits_per_axis) : bits_per_axis_(bits_per_axis) {
  if (bits_per_axis < 1 || bits_per_axis > 5)
    throw std::invalid_argument("bits_per_axis must be in [1, 5]");
  const int count = 1 << bits_per_axis;
  // The mean energy of levels +-1, +-3, ... is (count^2 - 1) / 3 per axis.
  scale_ = std::sqrt(3.0 / (2.0 * (count * count - 1)));
  levels_.resize(static_cast<std::size_t>(count));
  for (int i = 0; i < count; ++i)  // i-th level from the top, with Gray label i ^ (i >> 1)
    levels_[static_cast<std::size_t>(i ^ (i >> 1))] = scale_ * (count - 1 - 2 * i);
}

std::string SquareQam::name() const {
  return bits_per_axis_ == 1 ? "QPSK" : "QAM" + std::to_string(1 << bits_per_symbol());
}

std::vector<Complex> SquareQam::modulate(std::span<const Symbol> bits) const {
  const auto width = static_cast<std::size_t>(bits_per_axis_);
  if (bits.size() % (2 * width))
    throw std::invalid_argument("bit count is not a multiple of " + std::to_string(2 * width));
  const auto level = [&](std::size_t first) {
    std::size_t label = 0;
    for (std::size_t i = first; i < first + width; ++i) {
      if (bits[i] > 1) throw std::invalid_argument("bits must be 0 or 1");
      label = (label << 1) | bits[i];
    }
    return levels_[label];
  };
  std::vector<Complex> symbols;
  symbols.reserve(bits.size() / (2 * width));
  for (std::size_t i = 0; i < bits.size(); i += 2 * width)
    symbols.emplace_back(level(i), level(i + width));
  return symbols;
}

std::vector<Symbol> SquareQam::demodulate_hard(std::span<const Complex> received) const {
  const int count = 1 << bits_per_axis_;
  std::vector<Symbol> bits;
  bits.reserve(received.size() * static_cast<std::size_t>(bits_per_symbol()));
  const auto slice = [&](double y) {
    const double from_top = std::round((count - 1 - y / scale_) / 2.0);
    const int i = static_cast<int>(std::clamp(from_top, 0.0, count - 1.0));
    const int label = i ^ (i >> 1);
    for (int b = bits_per_axis_ - 1; b >= 0; --b) bits.push_back((label >> b) & 1);
  };
  for (const Complex& y : received) {
    slice(y.real());
    slice(y.imag());
  }
  return bits;
}

void SquareQam::axis_llr(double y, double n0, LlrMethod method, double* out) const {
  // p(y|a) is proportional to exp(-(y-a)^2 / n0), as each axis has variance n0/2.
  for (int b = 0; b < bits_per_axis_; ++b) {
    const int shift = bits_per_axis_ - 1 - b;
    double best[2] = {-std::numeric_limits<double>::infinity(),
                      -std::numeric_limits<double>::infinity()};
    for (std::size_t label = 0; label < levels_.size(); ++label) {
      const double d = y - levels_[label];
      double& top = best[(label >> shift) & 1];
      top = std::max(top, -d * d / n0);
    }
    out[b] = best[0] - best[1];
    if (method == LlrMethod::MaxLog) continue;
    // Log-sum-exp relative to the largest term, which cannot underflow.
    double sum[2] = {0.0, 0.0};
    for (std::size_t label = 0; label < levels_.size(); ++label) {
      const double d = y - levels_[label];
      const std::size_t bit = (label >> shift) & 1;
      sum[bit] += std::exp(-d * d / n0 - best[bit]);
    }
    out[b] += std::log(sum[0]) - std::log(sum[1]);
  }
}

std::vector<double> SquareQam::demodulate_llr(std::span<const Complex> received, double n0,
                                              LlrMethod method) const {
  if (!(n0 > 0.0)) throw std::invalid_argument("n0 must be positive");
  const auto width = static_cast<std::size_t>(bits_per_axis_);
  std::vector<double> llr(received.size() * 2 * width);
  for (std::size_t i = 0; i < received.size(); ++i) {
    axis_llr(received[i].real(), n0, method, &llr[2 * width * i]);
    axis_llr(received[i].imag(), n0, method, &llr[2 * width * i + width]);
  }
  return llr;
}

}  // namespace fec_bench
