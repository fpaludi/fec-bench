#include "fec_bench/channel.hpp"

#include <cmath>
#include <stdexcept>

namespace fec_bench {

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
  normal_.reset();
}

std::vector<Complex> AwgnChannel::transmit(std::span<const Complex> symbols) {
  const double sigma = std::sqrt(noise_variance_ / 2.0);
  std::vector<Complex> received(symbols.begin(), symbols.end());
  for (Complex& sample : received) {
    const double in_phase = normal_(rng_);
    const double quadrature = normal_(rng_);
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
