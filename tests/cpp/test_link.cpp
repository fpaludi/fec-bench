#include <gtest/gtest.h>

#include <algorithm>
#include <bit>
#include <cmath>
#include <random>

#include "fec_bench/bch_code.hpp"
#include "fec_bench/channel.hpp"
#include "fec_bench/reed_solomon_code.hpp"
#include "fec_bench/simulator.hpp"

using namespace fec_bench;

namespace {

/// LLRs of one received point, summed over the whole constellation.
struct BruteForceLlrs {
  std::vector<double> exact, maxlog;
};

BruteForceLlrs brute_force_llrs(const SquareQam& qam, Complex received, double noise_variance) {
  const auto points = qam.constellation();
  const int bits = qam.bits_per_symbol();
  BruteForceLlrs llrs;
  for (int bit = 0; bit < bits; ++bit) {
    double sum[2] = {0, 0};
    double nearest[2] = {1e9, 1e9};
    for (std::size_t label = 0; label < points.size(); ++label) {
      const std::size_t bit_value = (label >> (bits - 1 - bit)) & 1;
      const double distance = std::norm(received - points[label]);
      sum[bit_value] += std::exp(-distance / noise_variance);
      nearest[bit_value] = std::min(nearest[bit_value], distance);
    }
    llrs.exact.push_back(std::log(sum[0] / sum[1]));
    llrs.maxlog.push_back((nearest[1] - nearest[0]) / noise_variance);
  }
  return llrs;
}

SimulationConfig config_with_many_frame_errors() {
  SimulationConfig config;
  config.es_n0_db = 6.0;
  config.min_frame_errors = 200;
  config.seed = 11;
  return config;
}

SimulationConfig config_without_noise() {
  SimulationConfig config;
  config.es_n0_db = 30.0;
  return config;
}

}  // namespace

TEST(ModulationTest, ConstellationsHaveUnitEnergy) {
  for (int axis_bits : {1, 2, 3}) {
    // Arrange
    const SquareQam qam(axis_bits);

    // Act
    const auto points = qam.constellation();

    // Assert
    double energy = 0;
    for (const Complex& point : points) {
      energy += std::norm(point) / static_cast<double>(points.size());
    }
    ASSERT_NEAR(energy, 1.0, 1e-12);
  }
}

TEST(ModulationTest, NearestNeighboursDifferInOneBit) {
  for (int axis_bits : {1, 2, 3}) {
    // Arrange
    const SquareQam qam(axis_bits);

    // Act
    const auto points = qam.constellation();

    // Assert
    double nearest = 1e9;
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

TEST(ModulationTest, DemodulatorsMatchABruteForceSum) {
  std::mt19937 rng(3);
  std::normal_distribution<double> noise(0.0, 0.8);
  for (int axis_bits : {1, 2, 3}) {
    const SquareQam qam(axis_bits);
    for (double noise_variance : {0.05, 0.3, 2.0}) {
      for (int trial = 0; trial < 50; ++trial) {
        // Arrange
        const std::vector<Complex> received{{noise(rng), noise(rng)}};
        const auto expected = brute_force_llrs(qam, received[0], noise_variance);

        // Act
        const auto exact = qam.demodulate_llr(received, noise_variance, LlrMethod::Exact);
        const auto maxlog = qam.demodulate_llr(received, noise_variance, LlrMethod::MaxLog);
        const auto hard = qam.demodulate_hard(received);

        // Assert
        for (std::size_t bit = 0; bit < expected.exact.size(); ++bit) {
          ASSERT_NEAR(exact[bit], expected.exact[bit], 1e-9);
          ASSERT_NEAR(maxlog[bit], expected.maxlog[bit], 1e-9);
          ASSERT_EQ(hard[bit], (maxlog[bit] < 0 ? 1 : 0));
        }
      }
    }
  }
}

TEST(ModulationTest, LlrsOfFarPointsAtLowNoiseAreFinite) {
  // Arrange
  const std::vector<Complex> far{{50.0, -50.0}};

  // Act
  const auto llrs = Qam16().demodulate_llr(far, 1e-6, LlrMethod::Exact);

  // Assert
  ASSERT_EQ(llrs.size(), 4);
  for (double llr : llrs) {
    ASSERT_TRUE(std::isfinite(llr));
  }
}

TEST(AwgnChannelTest, AddsNoiseOfVarianceN0) {
  // Arrange
  AwgnChannel channel(7.0, 5);
  const std::vector<Complex> zeros(400000);
  const double expected = std::pow(10.0, -0.7) / 2;

  // Act
  const auto received = channel.transmit(zeros);

  // Assert
  double real = 0;
  double imag = 0;
  double cross = 0;
  for (const Complex& sample : received) {
    real += sample.real() * sample.real();
    imag += sample.imag() * sample.imag();
    cross += sample.real() * sample.imag();
  }
  const double count = 400000;
  ASSERT_NEAR(real / count, expected, 0.01 * expected);
  ASSERT_NEAR(imag / count, expected, 0.01 * expected);
  ASSERT_LT(std::abs(cross / count), 0.01 * expected);
}

TEST(AwgnChannelTest, NoiseIsGaussianIntoTheTails) {
  // Arrange
  AwgnChannel channel(-10.0 * std::log10(2.0), 8);  // unit variance in each of I and Q
  const std::vector<Complex> zeros(2'000'000);

  // Act
  const auto received = channel.transmit(zeros);

  // Assert
  const double count = 4e6;
  for (double limit : {0.0, 0.5, 1.0, 2.0, 3.0, 3.6, 3.7, 4.0, 4.5}) {
    double above = 0;
    double below = 0;
    for (const Complex& sample : received) {
      above += (sample.real() > limit ? 1 : 0) + (sample.imag() > limit ? 1 : 0);
      below += (sample.real() < -limit ? 1 : 0) + (sample.imag() < -limit ? 1 : 0);
    }
    const double expected = count * std::erfc(limit / std::sqrt(2.0)) / 2;
    ASSERT_NEAR(above, expected, 5 * std::sqrt(expected)) << "above " << limit;
    ASSERT_NEAR(below, expected, 5 * std::sqrt(expected)) << "below " << -limit;
  }
}

TEST(AwgnChannelTest, TheSameSeedRepeatsTheNoise) {
  // Arrange
  const std::vector<Complex> zeros(400000);

  // Act
  const auto first = AwgnChannel(7.0, 5).transmit(zeros);
  const auto second = AwgnChannel(7.0, 5).transmit(zeros);

  // Assert
  ASSERT_EQ(first, second);
}

TEST(SnrConversionTest, EsN0CountsTheInformationBitsOfASymbol) {
  // Act
  const double es_n0_db = ebn0_to_esn0_db(3.0, 0.5, 4);

  // Assert
  ASSERT_NEAR(es_n0_db, 3.0 + 10 * std::log10(2.0), 1e-12);
}

TEST(SimulatorTest, ResultsDoNotDependOnTheThreadCount) {
  // Arrange
  const BCHCode code(63, 2);
  SimulationConfig one_thread = config_with_many_frame_errors();
  one_thread.threads = 1;
  SimulationConfig seven_threads = config_with_many_frame_errors();
  seven_threads.threads = 7;

  // Act
  const auto one = simulate(code, Qpsk(), one_thread);
  const auto seven = simulate(code, Qpsk(), seven_threads);

  // Assert
  ASSERT_GE(one.frame_errors, 200);
  ASSERT_EQ(one.frames, seven.frames);
  ASSERT_EQ(one.info_bit_errors, seven.info_bit_errors);
  ASSERT_EQ(one.channel_bit_errors, seven.channel_bit_errors);
}

TEST(SimulatorTest, AnotherSeedGivesOtherNoise) {
  // Arrange
  const BCHCode code(63, 2);
  const SimulationConfig config = config_with_many_frame_errors();
  SimulationConfig other_seed = config;
  other_seed.seed = 12;

  // Act
  const auto result = simulate(code, Qpsk(), config);
  const auto other = simulate(code, Qpsk(), other_seed);

  // Assert
  ASSERT_NE(result.channel_bit_errors, other.channel_bit_errors);
}

// For hard-decision codes, LLR signs carry the same information.
TEST(SimulatorTest, LlrsAndHardDecisionsGiveTheSameErrors) {
  // Arrange
  const BCHCode code(63, 2);
  SimulationConfig soft_config = config_with_many_frame_errors();
  soft_config.demapper = Demapper::LlrMaxLog;
  SimulationConfig hard_config = config_with_many_frame_errors();
  hard_config.demapper = Demapper::Hard;

  // Act
  const auto soft = simulate(code, Qam16(), soft_config);
  const auto hard = simulate(code, Qam16(), hard_config);

  // Assert
  ASSERT_EQ(soft.info_bit_errors, hard.info_bit_errors);
}

TEST(SimulatorTest, StopsOnTheBitLimit) {
  // Arrange
  SimulationConfig config = config_without_noise();
  config.max_info_bits = 200000;

  // Act
  const auto result = simulate(ReedSolomonCode(15, 11), Qam16(), config);

  // Assert
  ASSERT_EQ(result.frame_errors, 0);
  ASSERT_GE(result.info_bits, 200000);
}

TEST(SimulatorTest, StopsOnRequest) {
  // Arrange
  SimulationConfig config = config_without_noise();
  config.max_info_bits = ~0ull;

  // Act
  const auto result = simulate(ReedSolomonCode(15, 11), Qam16(), config, [] { return true; });

  // Assert
  ASSERT_LT(result.info_bits, config.max_info_bits);  // it would never return without the request
}

TEST(SimulatorTest, RejectsALimitOfZeroFrameErrors) {
  // Arrange
  SimulationConfig config = config_without_noise();
  config.min_frame_errors = 0;

  // Act and assert
  ASSERT_THROW(simulate(ReedSolomonCode(15, 11), Qam16(), config), std::invalid_argument);
}
