#pragma once

#include <cstdint>
#include <random>
#include <span>
#include <vector>

#include "fec_bench/modulation.hpp"

namespace fec_bench {

/// Complex additive white Gaussian noise channel.
///
/// The SNR is Es/N0 in dB with Es = 1. N0 is the total noise variance, so each
/// of I and Q gets variance N0/2.
class AwgnChannel {
 public:
  explicit AwgnChannel(double es_n0_db, std::uint64_t seed = 0);

  double es_n0_db() const noexcept { return es_n0_db_; }

  double noise_variance() const noexcept { return noise_variance_; }

  void set_es_n0_db(double es_n0_db);
  void reseed(std::uint64_t seed);

  /// Returns the input plus noise. Consecutive calls draw fresh noise.
  std::vector<Complex> transmit(std::span<const Complex> symbols);

 private:
  double es_n0_db_ = 0.0, noise_variance_ = 1.0;
  std::mt19937_64 rng_;
  std::normal_distribution<double> normal_{0.0, 1.0};
};

/// Es/N0 = Eb/N0 * code rate * bits per modulation symbol, in dB. Eb is the
/// energy per information bit, so the rate loss of the code is included.
double ebn0_to_esn0_db(double eb_n0_db, double rate, int bits_per_symbol);
double esn0_to_ebn0_db(double es_n0_db, double rate, int bits_per_symbol);

}  // namespace fec_bench
