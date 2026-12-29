#include "fec_bench/modified_codes.hpp"

#include <algorithm>
#include <numeric>
#include <stdexcept>

namespace fec_bench {

namespace {

const LinearBlockCode& require_systematic(const std::shared_ptr<const LinearBlockCode>& base) {
  if (!base) throw std::invalid_argument("base code is null");
  if (!base->is_systematic()) throw std::invalid_argument("the base code must be systematic");
  return *base;
}

int checked_shortening(const LinearBlockCode& base, int s) {
  if (s < 0 || s >= base.k()) throw std::invalid_argument("shortening needs 0 <= s < k");
  return s;
}

Symbol field_sum(std::span<const Symbol> word) {
  return std::accumulate(word.begin(), word.end(), Symbol{0},
                         [](Symbol a, Symbol b) { return GaloisField::add(a, b); });
}

}  // namespace

ShortenedCode::ShortenedCode(std::shared_ptr<const LinearBlockCode> base, int s)
    // Braces: the arguments are evaluated left to right, so `base` is checked first.
    : LinearBlockCode{require_systematic(base).field(), base->n() - checked_shortening(*base, s),
                      base->k() - s},
      base_(std::move(base)),
      s_(s) {}

std::string ShortenedCode::name() const {
  return "Shortened " + base_->name() + " -> (" + std::to_string(n()) + "," + std::to_string(k()) + ")";
}

std::vector<Symbol> ShortenedCode::encode(std::span<const Symbol> message) const {
  check_word(message, k(), "message");
  std::vector<Symbol> padded(static_cast<std::size_t>(s_), 0);
  padded.insert(padded.end(), message.begin(), message.end());
  auto word = base_->encode(padded);
  word.erase(word.begin(), word.begin() + s_);
  return word;
}

DecodeResult ShortenedCode::decode(std::span<const Symbol> received) const {
  check_word(received, n(), "received word");
  std::vector<Symbol> padded(static_cast<std::size_t>(s_), 0);
  padded.insert(padded.end(), received.begin(), received.end());
  DecodeResult result = base_->decode(padded);
  const auto sent = result.codeword.begin() + s_;
  if (!result.success || std::any_of(result.codeword.begin(), sent, [](Symbol x) { return x != 0; }))
    return failure(received);
  result.codeword.erase(result.codeword.begin(), sent);
  result.message = extract_message(result.codeword);
  return result;
}

GFMatrix ShortenedCode::build_generator_matrix() const {
  const GFMatrix& g = base_->generator_matrix();
  const auto s = static_cast<std::size_t>(s_);
  GFMatrix out(field(), g.rows() - s, g.cols() - s);
  for (std::size_t r = 0; r < out.rows(); ++r)
    for (std::size_t c = 0; c < out.cols(); ++c) out(r, c) = g(r + s, c + s);
  return out;
}

GFMatrix ShortenedCode::build_parity_check_matrix() const {
  std::vector<std::size_t> kept(static_cast<std::size_t>(n()));
  std::iota(kept.begin(), kept.end(), static_cast<std::size_t>(s_));
  return base_->parity_check_matrix().select_columns(kept);
}

ExtendedCode::ExtendedCode(std::shared_ptr<const LinearBlockCode> base)
    : LinearBlockCode{require_systematic(base).field(), base->n() + 1, base->k()},
      base_(std::move(base)),
      t_(base_->t()) {}

std::string ExtendedCode::name() const {
  return "Extended " + base_->name() + " -> (" + std::to_string(n()) + "," + std::to_string(k()) + ")";
}

std::vector<Symbol> ExtendedCode::encode(std::span<const Symbol> message) const {
  auto word = base_->encode(message);
  word.push_back(field_sum(word));
  return word;
}

DecodeResult ExtendedCode::decode(std::span<const Symbol> received) const {
  check_word(received, n(), "received word");
  DecodeResult result = base_->decode(received.first(received.size() - 1));
  if (!result.success) return failure(received);
  // The parity symbol exposes base corrections that are really t+1 errors.
  const Symbol parity = field_sum(result.codeword);
  if (parity != received.back()) ++result.corrected;
  if (result.corrected > t_) return failure(received);
  result.codeword.push_back(parity);
  return result;
}

GFMatrix ExtendedCode::build_generator_matrix() const {
  const GFMatrix& g = base_->generator_matrix();
  GFMatrix out(field(), g.rows(), g.cols() + 1);
  for (std::size_t r = 0; r < g.rows(); ++r) {
    for (std::size_t c = 0; c < g.cols(); ++c) out(r, c) = g(r, c);
    out(r, g.cols()) = field_sum(g.row(r));
  }
  return out;
}

GFMatrix ExtendedCode::build_parity_check_matrix() const {
  const GFMatrix& h = base_->parity_check_matrix();
  GFMatrix out(field(), h.rows() + 1, h.cols() + 1);
  for (std::size_t r = 0; r < h.rows(); ++r)
    for (std::size_t c = 0; c < h.cols(); ++c) out(r, c) = h(r, c);
  for (std::size_t c = 0; c <= h.cols(); ++c) out(h.rows(), c) = 1;
  return out;
}

}  // namespace fec_bench
