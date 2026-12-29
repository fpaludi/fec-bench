#pragma once

#include <cstdint>
#include <functional>

#include "fec_bench/block_code.hpp"
#include "fec_bench/modulation.hpp"

namespace fec_bench {

enum class Demapper {
  Hard,       ///< Hard decisions into BlockCode::decode
  LlrExact,   ///< Exact LLRs into BlockCode::decode_llr
  LlrMaxLog,  ///< Max-log LLRs into BlockCode::decode_llr
};

struct SimulationConfig {
  double es_n0_db = 0.0;
  std::uint64_t min_frame_errors = 100;       ///< Stop once this many frames are wrong...
  std::uint64_t max_info_bits = 100'000'000;  ///< ...or this many information bits were sent.
  std::uint64_t seed = 0;
  int threads = 0;  ///< 0 uses every hardware thread. Does not affect the results.
  Demapper demapper = Demapper::Hard;
};

struct SimulationResult {
  std::uint64_t frames = 0;
  std::uint64_t frame_errors = 0;       ///< Frames with a wrong message.
  std::uint64_t undetected_errors = 0;  ///< Of those, the ones the decoder called good.
  std::uint64_t info_bits = 0;
  std::uint64_t info_bit_errors = 0;     ///< After decoding.
  std::uint64_t info_bit_errors_sq = 0;  ///< Sum over frames of (bit errors)^2.
  std::uint64_t channel_bits = 0;
  std::uint64_t channel_bit_errors = 0;  ///< Before decoding.

  SimulationResult& operator+=(const SimulationResult& other);
};

/// Monte Carlo of random messages through encoder, mapper, AWGN, demapper and
/// decoder at one SNR.
///
/// Frames are grouped in batches, each with its own seed, and the stopping rule
/// is applied to batches in order. The result depends on the configuration and
/// not on the thread count. `should_stop` is polled from the calling thread;
/// returning true ends the run early.
SimulationResult simulate(const BlockCode& code, const Modulation& modulation,
                          const SimulationConfig& config,
                          const std::function<bool()>& should_stop = {});

}  // namespace fec_bench
