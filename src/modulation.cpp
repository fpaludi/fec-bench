#include "fec_bench/modulation.hpp"

#include <algorithm>
#include <cmath>
#include <limits>
#include <stdexcept>

namespace fec_bench {

std::vector<Complex> Modulation::constellation() const {
  std::vector<Symbol> bits;
  for (int label = 0; label < (1 << bits_per_symbol()); ++label) {
    for (int bit = bits_per_symbol() - 1; bit >= 0; --bit) {
      bits.push_back((label >> bit) & 1);
    }
  }
  return modulate(bits);
}

SquareQam::SquareQam(int bits_per_axis) : bits_per_axis_(bits_per_axis) {
  if (bits_per_axis < 1 || bits_per_axis > 5) {
    throw std::invalid_argument("bits_per_axis must be in [1, 5]");
  }
  const int count = 1 << bits_per_axis;
  // The mean energy of levels +-1, +-3, ... is (count^2 - 1) / 3 per axis.
  scale_ = std::sqrt(3.0 / (2.0 * (count * count - 1)));
  levels_.resize(static_cast<std::size_t>(count));
  for (int position = 0; position < count; ++position) {  // from the top level down
    levels_[static_cast<std::size_t>(position ^ (position >> 1))] =
        scale_ * (count - 1 - 2 * position);
  }
  for (int position = 0; position < count - 1; ++position) {
    thresholds_.push_back(scale_ * (count - 2 - 2 * position));
  }
}

std::string SquareQam::name() const {
  return bits_per_axis_ == 1 ? "QPSK" : "QAM" + std::to_string(1 << bits_per_symbol());
}

std::vector<Complex> SquareQam::modulate(std::span<const Symbol> bits) const {
  const auto width = static_cast<std::size_t>(bits_per_axis_);
  if (bits.size() % (2 * width)) {
    throw std::invalid_argument("bit count is not a multiple of " + std::to_string(2 * width));
  }
  const auto level = [&](std::size_t first) {
    std::size_t label = 0;
    for (std::size_t index = first; index < first + width; ++index) {
      if (bits[index] > 1) {
        throw std::invalid_argument("bits must be 0 or 1");
      }
      label = (label << 1) | bits[index];
    }
    return levels_[label];
  };
  std::vector<Complex> symbols;
  symbols.reserve(bits.size() / (2 * width));
  for (std::size_t index = 0; index < bits.size(); index += 2 * width) {
    symbols.emplace_back(level(index), level(index + width));
  }
  return symbols;
}

std::vector<Symbol> SquareQam::demodulate_hard(std::span<const Complex> received) const {
  std::vector<Symbol> bits(received.size() * static_cast<std::size_t>(bits_per_symbol()));
  auto next = bits.begin();
  const auto slice = [&](double sample) {
    // Counting thresholds has no branch that depends on the noise, which makes it fast.
    int position = 0;  // from the top level down
    for (double threshold : thresholds_) {
      position += sample <= threshold ? 1 : 0;
    }
    const int label = position ^ (position >> 1);
    for (int bit = bits_per_axis_ - 1; bit >= 0; --bit) {
      *next++ = (label >> bit) & 1;
    }
  };
  for (const Complex& sample : received) {
    slice(sample.real());
    slice(sample.imag());
  }
  return bits;
}

void SquareQam::axis_llr(double sample, double noise_variance, LlrMethod method,
                         double* out) const {
  // p(y|a) is proportional to exp(-(y-a)^2 / N0), as each axis has variance N0/2.
  for (int bit = 0; bit < bits_per_axis_; ++bit) {
    const int shift = bits_per_axis_ - 1 - bit;
    double best[2] = {-std::numeric_limits<double>::infinity(),
                      -std::numeric_limits<double>::infinity()};
    for (std::size_t label = 0; label < levels_.size(); ++label) {
      const double distance = sample - levels_[label];
      double& top = best[(label >> shift) & 1];
      top = std::max(top, -distance * distance / noise_variance);
    }
    out[bit] = best[0] - best[1];
    if (method == LlrMethod::MaxLog) {
      continue;
    }
    // Log-sum-exp relative to the largest term, which cannot underflow.
    double sum[2] = {0.0, 0.0};
    for (std::size_t label = 0; label < levels_.size(); ++label) {
      const double distance = sample - levels_[label];
      const std::size_t bit_value = (label >> shift) & 1;
      sum[bit_value] += std::exp(-distance * distance / noise_variance - best[bit_value]);
    }
    out[bit] += std::log(sum[0]) - std::log(sum[1]);
  }
}

std::vector<double> SquareQam::demodulate_llr(std::span<const Complex> received,
                                              double noise_variance, LlrMethod method) const {
  if (!(noise_variance > 0.0)) {
    throw std::invalid_argument("noise_variance must be positive");
  }
  const auto width = static_cast<std::size_t>(bits_per_axis_);
  std::vector<double> llr(received.size() * 2 * width);
  for (std::size_t index = 0; index < received.size(); ++index) {
    axis_llr(received[index].real(), noise_variance, method, &llr[2 * width * index]);
    axis_llr(received[index].imag(), noise_variance, method, &llr[2 * width * index + width]);
  }
  return llr;
}

}  // namespace fec_bench
