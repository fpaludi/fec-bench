#include "fec_bench/simulator.hpp"

#include <algorithm>
#include <atomic>
#include <bit>
#include <chrono>
#include <condition_variable>
#include <exception>
#include <map>
#include <mutex>
#include <random>
#include <stdexcept>
#include <thread>

#include "fec_bench/channel.hpp"

namespace fec_bench {

namespace {

/// SplitMix64 finaliser: turns (seed, stream) into well-separated seeds.
std::uint64_t mix(std::uint64_t seed, std::uint64_t stream) {
  std::uint64_t state = seed + 0x9E3779B97F4A7C15ull * (stream + 1);
  state = (state ^ (state >> 30)) * 0xBF58476D1CE4E5B9ull;
  state = (state ^ (state >> 27)) * 0x94D049BB133111EBull;
  return state ^ (state >> 31);
}

std::uint64_t bit_differences(std::span<const Symbol> left, std::span<const Symbol> right) {
  std::uint64_t count = 0;
  for (std::size_t index = 0; index < left.size(); ++index) {
    count += static_cast<std::uint64_t>(
        std::popcount(static_cast<unsigned>(left[index] ^ right[index])));
  }
  return count;
}

SimulationResult run_batch(const BlockCode& code, const Modulation& modulation,
                           const SimulationConfig& config, int frames, std::uint64_t index) {
  std::mt19937_64 data_rng(mix(config.seed, 2 * index));
  AwgnChannel channel(config.es_n0_db, mix(config.seed, 2 * index + 1));
  std::uniform_int_distribution<int> draw(0, static_cast<int>(code.field().order()) - 1);

  // The frames of a batch are sent back to back, so a modulation symbol may
  // carry bits of two frames. Zeros fill the last symbol.
  std::vector<std::vector<Symbol>> messages;
  std::vector<Symbol> sent;
  for (int frame = 0; frame < frames; ++frame) {
    std::vector<Symbol> message(static_cast<std::size_t>(code.message_length()));
    for (Symbol& symbol : message) {
      symbol = static_cast<Symbol>(draw(data_rng));
    }
    const auto word = code.encode(message);
    sent.insert(sent.end(), word.begin(), word.end());
    messages.push_back(std::move(message));
  }
  auto bits = symbols_to_bits(sent, code.bits_per_symbol());
  const std::size_t coded_bits = bits.size();
  const auto width = static_cast<std::size_t>(modulation.bits_per_symbol());
  bits.resize((coded_bits + width - 1) / width * width, 0);

  const auto received = channel.transmit(modulation.modulate(bits));

  std::vector<double> llr;
  std::vector<Symbol> decisions;
  if (config.demapper == Demapper::Hard) {
    decisions = modulation.demodulate_hard(received);
  } else {
    llr = modulation.demodulate_llr(
        received, channel.noise_variance(),
        config.demapper == Demapper::LlrExact ? LlrMethod::Exact : LlrMethod::MaxLog);
    decisions.resize(llr.size());
    std::transform(llr.begin(), llr.end(), decisions.begin(),
                   [](double value) { return static_cast<Symbol>(value < 0.0); });
  }

  SimulationResult result;
  result.channel_bits = coded_bits;
  result.channel_bit_errors = bit_differences(std::span(bits).first(coded_bits), decisions);

  const std::size_t frame_bits = coded_bits / static_cast<std::size_t>(frames);
  for (std::size_t frame = 0; frame < messages.size(); ++frame) {
    const DecodeResult decoded =
        config.demapper == Demapper::Hard
            ? code.decode(
                  bits_to_symbols(std::span(decisions).subspan(frame * frame_bits, frame_bits),
                                  code.bits_per_symbol()))
            : code.decode_llr(std::span(llr).subspan(frame * frame_bits, frame_bits));
    const std::uint64_t errors = bit_differences(messages[frame], decoded.message);
    result.info_bit_errors += errors;
    result.info_bit_errors_sq += errors * errors;
    if (errors > 0) {
      ++result.frame_errors;
      if (decoded.success) {
        ++result.undetected_errors;
      }
    }
  }
  result.frames = static_cast<std::uint64_t>(frames);
  result.info_bits =
      result.frames * static_cast<std::uint64_t>(code.message_length() * code.bits_per_symbol());
  return result;
}

}  // namespace

SimulationResult& SimulationResult::operator+=(const SimulationResult& other) {
  frames += other.frames;
  frame_errors += other.frame_errors;
  undetected_errors += other.undetected_errors;
  info_bits += other.info_bits;
  info_bit_errors += other.info_bit_errors;
  info_bit_errors_sq += other.info_bit_errors_sq;
  channel_bits += other.channel_bits;
  channel_bit_errors += other.channel_bit_errors;
  return *this;
}

SimulationResult simulate(const BlockCode& code, const Modulation& modulation,
                          const SimulationConfig& config,
                          const std::function<bool()>& should_stop) {
  if (config.min_frame_errors == 0 || config.max_info_bits == 0) {
    throw std::invalid_argument("min_frame_errors and max_info_bits must be positive");
  }
  if (config.threads < 0) {
    throw std::invalid_argument("threads must not be negative");
  }

  const int coded_bits = code.codeword_length() * code.bits_per_symbol();
  // Small enough for the samples of a batch to stay in the fastest caches.
  const int frames_per_batch = std::max(1, 8192 / coded_bits);

  std::mutex mutex;
  std::condition_variable finished;
  std::map<std::uint64_t, SimulationResult> pending;  // done, waiting for earlier batches
  std::uint64_t next_to_commit = 0;
  std::atomic<std::uint64_t> next_batch{0};
  std::atomic<bool> stop{false};
  std::exception_ptr error;
  SimulationResult total;

  const auto worker = [&] {
    try {
      while (!stop) {
        const std::uint64_t index = next_batch++;
        const SimulationResult batch = run_batch(code, modulation, config, frames_per_batch, index);
        const std::lock_guard lock(mutex);
        pending.emplace(index, batch);
        for (auto iter = pending.begin();
             !stop && iter != pending.end() && iter->first == next_to_commit;
             iter = pending.erase(iter), ++next_to_commit) {
          total += iter->second;
          if (total.frame_errors >= config.min_frame_errors ||
              total.info_bits >= config.max_info_bits) {
            stop = true;
          }
        }
      }
    } catch (...) {
      const std::lock_guard lock(mutex);
      if (!error) {
        error = std::current_exception();
      }
      stop = true;
    }
    finished.notify_all();
  };

  const unsigned hardware = std::max(1u, std::thread::hardware_concurrency());
  const unsigned count = config.threads > 0 ? static_cast<unsigned>(config.threads) : hardware;
  {
    std::vector<std::jthread> pool;
    // If a thread cannot start, the ones already running must still end.
    try {
      for (unsigned index = 0; index < count; ++index) {
        pool.emplace_back(worker);
      }
      std::unique_lock lock(mutex);
      while (!stop) {
        finished.wait_for(lock, std::chrono::milliseconds(100));
        lock.unlock();
        if (should_stop && should_stop()) {
          stop = true;
        }
        lock.lock();
      }
    } catch (...) {
      stop = true;
      throw;
    }
  }  // joins
  if (error) {
    std::rethrow_exception(error);
  }
  return total;
}

}  // namespace fec_bench
