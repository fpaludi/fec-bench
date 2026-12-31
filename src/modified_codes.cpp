#include "fec_bench/modified_codes.hpp"

#include <algorithm>
#include <numeric>
#include <stdexcept>

namespace fec_bench {

namespace {

const LinearBlockCode& require_systematic(const std::shared_ptr<const LinearBlockCode>& base) {
  if (!base) {
    throw std::invalid_argument("base code is null");
  }
  if (!base->is_systematic()) {
    throw std::invalid_argument("the base code must be systematic");
  }
  return *base;
}

int checked_shortening(const LinearBlockCode& base, int shortened_by) {
  if (shortened_by < 0 || shortened_by >= base.message_length()) {
    throw std::invalid_argument("shortening needs 0 <= shortened_by < message_length");
  }
  return shortened_by;
}

Symbol field_sum(std::span<const Symbol> word) {
  return std::accumulate(word.begin(), word.end(), Symbol{0},
                         [](Symbol left, Symbol right) { return GaloisField::add(left, right); });
}

}  // namespace

ShortenedCode::ShortenedCode(std::shared_ptr<const LinearBlockCode> base, int shortened_by)
    // Braces: the arguments are evaluated left to right, so `base` is checked first.
    : LinearBlockCode{require_systematic(base).field(),
                      base->codeword_length() - checked_shortening(*base, shortened_by),
                      base->message_length() - shortened_by},
      base_(std::move(base)),
      shortened_by_(shortened_by) {}

std::string ShortenedCode::name() const {
  return "Shortened " + base_->name() + " -> (" + std::to_string(codeword_length()) + "," +
         std::to_string(message_length()) + ")";
}

std::vector<Symbol> ShortenedCode::encode(std::span<const Symbol> message) const {
  check_word(message, message_length(), "message");
  std::vector<Symbol> padded(static_cast<std::size_t>(shortened_by_), 0);
  padded.insert(padded.end(), message.begin(), message.end());
  auto word = base_->encode(padded);
  word.erase(word.begin(), word.begin() + shortened_by_);
  return word;
}

DecodeResult ShortenedCode::decode(std::span<const Symbol> received) const {
  check_word(received, codeword_length(), "received word");
  std::vector<Symbol> padded(static_cast<std::size_t>(shortened_by_), 0);
  padded.insert(padded.end(), received.begin(), received.end());
  DecodeResult result = base_->decode(padded);
  const auto sent = result.codeword.begin() + shortened_by_;
  if (!result.success ||
      std::any_of(result.codeword.begin(), sent, [](Symbol symbol) { return symbol != 0; })) {
    return failure(received);
  }
  result.codeword.erase(result.codeword.begin(), sent);
  return make_result(std::move(result.codeword), result.corrected, true);
}

GFMatrix ShortenedCode::build_generator_matrix() const {
  const GFMatrix& base_generator = base_->generator_matrix();
  const auto offset = static_cast<std::size_t>(shortened_by_);
  GFMatrix out(field(), base_generator.rows() - offset, base_generator.cols() - offset);
  for (std::size_t row = 0; row < out.rows(); ++row) {
    for (std::size_t col = 0; col < out.cols(); ++col) {
      out(row, col) = base_generator(row + offset, col + offset);
    }
  }
  return out;
}

GFMatrix ShortenedCode::build_parity_check_matrix() const {
  std::vector<std::size_t> kept(static_cast<std::size_t>(codeword_length()));
  std::iota(kept.begin(), kept.end(), static_cast<std::size_t>(shortened_by_));
  return base_->parity_check_matrix().select_columns(kept);
}

ExtendedCode::ExtendedCode(std::shared_ptr<const LinearBlockCode> base)
    : LinearBlockCode{require_systematic(base).field(), base->codeword_length() + 1,
                      base->message_length()},
      base_(std::move(base)),
      correctable_errors_(base_->correctable_errors()) {}

std::string ExtendedCode::name() const {
  return "Extended " + base_->name() + " -> (" + std::to_string(codeword_length()) + "," +
         std::to_string(message_length()) + ")";
}

std::vector<Symbol> ExtendedCode::encode(std::span<const Symbol> message) const {
  auto word = base_->encode(message);
  word.push_back(field_sum(word));
  return word;
}

DecodeResult ExtendedCode::decode(std::span<const Symbol> received) const {
  check_word(received, codeword_length(), "received word");
  DecodeResult result = base_->decode(received.first(received.size() - 1));
  if (!result.success) {
    return failure(received);
  }
  // The parity symbol exposes base corrections that are really t+1 errors.
  const Symbol parity = field_sum(result.codeword);
  if (parity != received.back()) {
    ++result.corrected;
  }
  if (result.corrected > correctable_errors_) {
    return failure(received);
  }
  result.codeword.push_back(parity);
  return make_result(std::move(result.codeword), result.corrected, true);
}

GFMatrix ExtendedCode::build_generator_matrix() const {
  const GFMatrix& base_generator = base_->generator_matrix();
  GFMatrix out(field(), base_generator.rows(), base_generator.cols() + 1);
  for (std::size_t row = 0; row < base_generator.rows(); ++row) {
    for (std::size_t col = 0; col < base_generator.cols(); ++col) {
      out(row, col) = base_generator(row, col);
    }
    out(row, base_generator.cols()) = field_sum(base_generator.row(row));
  }
  return out;
}

GFMatrix ExtendedCode::build_parity_check_matrix() const {
  const GFMatrix& base_check = base_->parity_check_matrix();
  GFMatrix out(field(), base_check.rows() + 1, base_check.cols() + 1);
  for (std::size_t row = 0; row < base_check.rows(); ++row) {
    for (std::size_t col = 0; col < base_check.cols(); ++col) {
      out(row, col) = base_check(row, col);
    }
  }
  for (std::size_t col = 0; col <= base_check.cols(); ++col) {
    out(base_check.rows(), col) = 1;
  }
  return out;
}

}  // namespace fec_bench
