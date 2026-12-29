#pragma once

#include <cstdint>
#include <functional>

#include "fec_bench/block_code.hpp"
#include "fec_bench/modulation.hpp"

namespace fec_bench {

/// What the decoder receives.
enum class Demapper {
  Hard,       ///< Hard decisions into BlockCode::decode
  LlrExact,   ///< Exact LLRs into BlockCode::decode_llr
  LlrMaxLog,  ///< Max-log LLRs into BlockCode::decode_llr
};

/// Settings of a simulation.
struct SimulationConfig {
  double es_n0_db = 0.0;                      ///< Es/N0 in dB.
  std::uint64_t min_frame_errors = 100;       ///< Stop once this many frames are wrong...
  std::uint64_t max_info_bits = 100'000'000;  ///< ...or this many information bits were sent.
  std::uint64_t seed = 0;                     ///< Seed of the messages and the noise.
  int threads = 0;  ///< 0 uses every hardware thread. Does not affect the results.
  Demapper demapper = Demapper::Hard;  ///< What the decoder receives.
};

/// Error counts of a simulation.
struct SimulationResult {
  std::uint64_t frames = 0;              ///< Codewords sent.
  std::uint64_t frame_errors = 0;        ///< Frames with a wrong message.
  std::uint64_t undetected_errors = 0;   ///< Of those, the ones the decoder called good.
  std::uint64_t info_bits = 0;           ///< Message bits sent.
  std::uint64_t info_bit_errors = 0;     ///< After decoding.
  std::uint64_t info_bit_errors_sq = 0;  ///< Sum over frames of (bit errors)^2.
  std::uint64_t channel_bits = 0;        ///< Codeword bits sent.
  std::uint64_t channel_bit_errors = 0;  ///< Before decoding.

  /// Adds the counts of another run.
  SimulationResult& operator+=(const SimulationResult& other);
};

/// Runs random messages through encoder, mapper, AWGN, demapper and decoder at one
/// SNR.
///
/// Frames are grouped in batches, each with its own seed, and the stopping rule is
/// applied to batches in order. The result depends on the configuration and not on
/// the number of threads.
///
/// @param code Code to test. Several threads use it at the same time.
/// @param modulation Modulation to use.
/// @param config SNR, stopping rule, seed, threads and demapper.
/// @param should_stop If given, polled from the calling thread. Returning true ends
///     the run early.
/// @return The error counts.
/// @throws std::invalid_argument If a limit is zero or the number of threads is
///     negative.
SimulationResult simulate(const BlockCode& code, const Modulation& modulation,
                          const SimulationConfig& config,
                          const std::function<bool()>& should_stop = {});

}  // namespace fec_bench
