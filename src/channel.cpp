#include "fec_bench/channel.hpp"

#include <array>
#include <cmath>
#include <stdexcept>

namespace fec_bench {

namespace {

/// Draws standard normal samples with the ziggurat method of Marsaglia and Tsang (2000).
/// The distribution is exact, tails included, and about four times faster than
/// std::normal_distribution, which took most of the time of a simulation.
///
/// The area under exp(-x^2 / 2), x > 0, is covered by 256 layers of equal area, stacked
/// from the widest to the narrowest. A point drawn in a random layer is kept if it is
/// under the curve, and almost always it is so far inside that one comparison is enough.
class Ziggurat {
 public:
  Ziggurat() {
    widths_[0] = k_layer_area / density(k_tail_start);  // as wide as if the tail were a rectangle
    widths_[1] = k_tail_start;
    for (std::size_t layer = 2; layer < k_layers; ++layer) {
      const double below = widths_[layer - 1];
      widths_[layer] = std::sqrt(-2.0 * std::log(k_layer_area / below + density(below)));
    }
    widths_[k_layers] = 0.0;
    for (std::size_t layer = 0; layer <= k_layers; ++layer) {
      heights_[layer] = density(widths_[layer]);
    }
  }

  double operator()(std::mt19937_64& rng) const {
    while (true) {
      // One draw gives the layer, in its low 8 bits, and a position in [-1, 1), in the rest.
      const std::uint64_t bits = rng();
      const std::size_t layer = bits % k_layers;
      const double position = static_cast<double>(static_cast<std::int64_t>(bits) >> 10) * 0x1p-53;
      const double sample = position * widths_[layer];
      if (std::abs(sample) < widths_[layer + 1]) {
        return sample;  // under the curve at any height of the layer
      }
      if (layer == 0) {
        return std::copysign(tail(rng), sample);
      }
      const double height =
          heights_[layer] + uniform(rng) * (heights_[layer + 1] - heights_[layer]);
      if (height < density(sample)) {
        return sample;
      }
    }
  }

 private:
  static constexpr std::size_t k_layers = 256;
  // Published for 256 layers: where the tail starts, and the area of each layer.
  static constexpr double k_tail_start = 3.6541528853610088;
  static constexpr double k_layer_area = 0.00492867323399;

  static double density(double value) { return std::exp(-value * value / 2.0); }

  /// Uniform in (0, 1], so its logarithm is finite.
  static double uniform(std::mt19937_64& rng) {
    return static_cast<double>(static_cast<std::int64_t>(rng() >> 11) + 1) * 0x1p-53;
  }

  /// A sample beyond k_tail_start, with Marsaglia's method for the tail.
  static double tail(std::mt19937_64& rng) {
    while (true) {
      const double beyond = -std::log(uniform(rng)) / k_tail_start;
      if (-2.0 * std::log(uniform(rng)) >= beyond * beyond) {
        return k_tail_start + beyond;
      }
    }
  }

  std::array<double, k_layers + 1> widths_, heights_;
};

const Ziggurat k_standard_normal;

}  // namespace

AwgnChannel::AwgnChannel(double es_n0_db, std::uint64_t seed) : rng_(seed) {
  set_es_n0_db(es_n0_db);
}

void AwgnChannel::set_es_n0_db(double es_n0_db) {
  if (!std::isfinite(es_n0_db)) {
    throw std::invalid_argument("the SNR must be finite");
  }
  es_n0_db_ = es_n0_db;
  noise_variance_ = std::pow(10.0, -es_n0_db / 10.0);
}

void AwgnChannel::reseed(std::uint64_t seed) {
  rng_.seed(seed);
}

std::vector<Complex> AwgnChannel::transmit(std::span<const Complex> symbols) {
  const double sigma = std::sqrt(noise_variance_ / 2.0);
  std::vector<Complex> received(symbols.begin(), symbols.end());
  for (Complex& sample : received) {
    const double in_phase = k_standard_normal(rng_);
    const double quadrature = k_standard_normal(rng_);
    sample += Complex(sigma * in_phase, sigma * quadrature);
  }
  return received;
}

namespace {
double rate_gain_db(double rate, int bits_per_symbol) {
  if (!(rate > 0.0 && rate <= 1.0) || bits_per_symbol < 1) {
    throw std::invalid_argument("need 0 < rate <= 1 and bits_per_symbol >= 1");
  }
  return 10.0 * std::log10(rate * bits_per_symbol);
}
}  // namespace

double ebn0_to_esn0_db(double eb_n0_db, double rate, int bits_per_symbol) {
  return eb_n0_db + rate_gain_db(rate, bits_per_symbol);
}

double esn0_to_ebn0_db(double es_n0_db, double rate, int bits_per_symbol) {
  return es_n0_db - rate_gain_db(rate, bits_per_symbol);
}

}  // namespace fec_bench
