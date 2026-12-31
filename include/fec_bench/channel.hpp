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
  /// Makes a channel with its own noise generator.
  ///
  /// @param es_n0_db Es/N0 in dB.
  /// @param seed Seed of the noise. The same seed gives the same noise.
  /// @throws std::invalid_argument If es_n0_db is not finite.
  explicit AwgnChannel(double es_n0_db, std::uint64_t seed = 0);

  /// Es/N0 in dB.
  double es_n0_db() const noexcept { return es_n0_db_; }

  /// Total noise variance over I and Q, N0.
  double noise_variance() const noexcept { return noise_variance_; }

  /// Changes the SNR without restarting the noise.
  ///
  /// @param es_n0_db Es/N0 in dB.
  /// @throws std::invalid_argument If it is not finite.
  void set_es_n0_db(double es_n0_db);

  /// Restarts the noise.
  ///
  /// @param seed New seed.
  void reseed(std::uint64_t seed);

  /// Adds noise. Consecutive calls draw fresh noise.
  ///
  /// @param symbols Transmitted symbols, with unit average energy.
  /// @return The received symbols.
  std::vector<Complex> transmit(std::span<const Complex> symbols);

 private:
  double es_n0_db_ = 0.0, noise_variance_ = 1.0;
  std::mt19937_64 rng_;
  std::normal_distribution<double> normal_{0.0, 1.0};
};

/// Converts Eb/N0 to Es/N0 = Eb/N0 * rate * bits_per_symbol, in dB.
///
/// Eb is the energy per information bit, so the rate loss of the code is included.
///
/// @param eb_n0_db Eb/N0 in dB.
/// @param rate Code rate, in (0, 1]. Use 1 for an uncoded link.
/// @param bits_per_symbol Bits per modulation symbol.
/// @return Es/N0 in dB.
/// @throws std::invalid_argument If rate or bits_per_symbol is out of range.
double ebn0_to_esn0_db(double eb_n0_db, double rate, int bits_per_symbol);

/// Converts Es/N0 to Eb/N0. The inverse of ebn0_to_esn0_db().
///
/// @param es_n0_db Es/N0 in dB.
/// @param rate Code rate, in (0, 1]. Use 1 for an uncoded link.
/// @param bits_per_symbol Bits per modulation symbol.
/// @return Eb/N0 in dB.
/// @throws std::invalid_argument If rate or bits_per_symbol is out of range.
double esn0_to_ebn0_db(double es_n0_db, double rate, int bits_per_symbol);

}  // namespace fec_bench
