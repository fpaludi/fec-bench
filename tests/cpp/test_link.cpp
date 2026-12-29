#include <gtest/gtest.h>

#include <bit>
#include <cmath>
#include <random>

#include "fec_bench/bch_code.hpp"
#include "fec_bench/channel.hpp"
#include "fec_bench/reed_solomon_code.hpp"
#include "fec_bench/simulator.hpp"

using namespace fec_bench;

TEST(ModulationTest, ConstellationsHaveUnitEnergyAndGrayLabels) {
  for (int axis_bits : {1, 2, 3}) {
    const SquareQam qam(axis_bits);
    const auto points = qam.constellation();
    double energy = 0;
    double nearest = 1e9;
    for (const Complex& point : points) {
      energy += std::norm(point) / static_cast<double>(points.size());
    }
    ASSERT_NEAR(energy, 1.0, 1e-12);
    for (std::size_t first = 0; first < points.size(); ++first) {
      for (std::size_t second = 0; second < first; ++second) {
        nearest = std::min(nearest, std::abs(points[first] - points[second]));
      }
    }
    for (std::size_t first = 0; first < points.size(); ++first) {
      for (std::size_t second = 0; second < first; ++second) {
        if (std::abs(points[first] - points[second]) < 1.01 * nearest) {
          ASSERT_EQ(std::popcount(first ^ second), 1);
        }
      }
    }
  }
}

TEST(ModulationTest, LlrsMatchABruteForceSum) {
  std::mt19937 rng(3);
  std::normal_distribution<double> noise(0.0, 0.8);
  for (int axis_bits : {1, 2}) {
    const SquareQam qam(axis_bits);
    const auto points = qam.constellation();
    const int bits = qam.bits_per_symbol();
    for (double noise_variance : {0.05, 0.3, 2.0}) {
      for (int trial = 0; trial < 50; ++trial) {
        const std::vector<Complex> received{{noise(rng), noise(rng)}};
        const auto exact = qam.demodulate_llr(received, noise_variance, LlrMethod::Exact);
        const auto maxlog = qam.demodulate_llr(received, noise_variance, LlrMethod::MaxLog);
        const auto hard = qam.demodulate_hard(received);
        for (int bit = 0; bit < bits; ++bit) {
          double sum[2] = {0, 0};
          double nearest[2] = {1e9, 1e9};
          for (std::size_t label = 0; label < points.size(); ++label) {
            const std::size_t bit_value = (label >> (bits - 1 - bit)) & 1;
            const double distance = std::norm(received[0] - points[label]);
            sum[bit_value] += std::exp(-distance / noise_variance);
            nearest[bit_value] = std::min(nearest[bit_value], distance);
          }
          const auto index = static_cast<std::size_t>(bit);
          ASSERT_NEAR(exact[index], std::log(sum[0] / sum[1]), 1e-9);
          ASSERT_NEAR(maxlog[index], (nearest[1] - nearest[0]) / noise_variance, 1e-9);
          ASSERT_EQ(hard[index], (maxlog[index] < 0 ? 1 : 0));
        }
      }
    }
  }
  // Far points at low noise must not overflow or give NaN.
  const std::vector<Complex> far{{50.0, -50.0}};
  for (double llr : Qam16().demodulate_llr(far, 1e-6, LlrMethod::Exact)) {
    ASSERT_TRUE(std::isfinite(llr));
  }
}

TEST(AwgnChannelTest, AddsNoiseOfVarianceN0) {
  AwgnChannel channel(7.0, 5);
  const std::vector<Complex> zeros(400000);
  double real = 0;
  double imag = 0;
  double cross = 0;
  for (const Complex& sample : channel.transmit(zeros)) {
    real += sample.real() * sample.real();
    imag += sample.imag() * sample.imag();
    cross += sample.real() * sample.imag();
  }
  const double expected = std::pow(10.0, -0.7) / 2;
  const double count = 400000;
  ASSERT_NEAR(real / count, expected, 0.01 * expected);
  ASSERT_NEAR(imag / count, expected, 0.01 * expected);
  ASSERT_LT(std::abs(cross / count), 0.01 * expected);
  ASSERT_EQ(AwgnChannel(7.0, 5).transmit(zeros), AwgnChannel(7.0, 5).transmit(zeros));
  ASSERT_NEAR(ebn0_to_esn0_db(3.0, 0.5, 4), 3.0 + 10 * std::log10(2.0), 1e-12);
}

TEST(SimulatorTest, ResultsDoNotDependOnTheThreadCount) {
  const BCHCode code(63, 2);
  SimulationConfig config;
  config.es_n0_db = 6.0;
  config.min_frame_errors = 200;
  config.seed = 11;
  config.threads = 1;
  const auto one = simulate(code, Qpsk(), config);
  config.threads = 7;
  const auto seven = simulate(code, Qpsk(), config);
  ASSERT_GE(one.frame_errors, 200);
  ASSERT_EQ(one.frames, seven.frames);
  ASSERT_EQ(one.info_bit_errors, seven.info_bit_errors);
  ASSERT_EQ(one.channel_bit_errors, seven.channel_bit_errors);
  config.seed = 12;
  ASSERT_NE(simulate(code, Qpsk(), config).channel_bit_errors, one.channel_bit_errors);

  // For hard-decision codes, LLR signs carry the same information.
  config.demapper = Demapper::LlrMaxLog;
  const auto soft = simulate(code, Qam16(), config);
  config.demapper = Demapper::Hard;
  const auto hard = simulate(code, Qam16(), config);
  ASSERT_EQ(soft.info_bit_errors, hard.info_bit_errors);
}

TEST(SimulatorTest, StopsOnBitLimitOnRequestAndOnBadInput) {
  const ReedSolomonCode code(15, 11);
  SimulationConfig config;
  config.es_n0_db = 30.0;
  config.max_info_bits = 200000;
  const auto result = simulate(code, Qam16(), config);
  ASSERT_EQ(result.frame_errors, 0);
  ASSERT_GE(result.info_bits, 200000);
  config.max_info_bits = ~0ull;
  simulate(code, Qam16(), config, [] { return true; });  // returns
  config.min_frame_errors = 0;
  ASSERT_THROW(simulate(code, Qam16(), config), std::invalid_argument);
}
