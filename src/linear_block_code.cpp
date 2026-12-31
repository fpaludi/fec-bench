#include "fec_bench/linear_block_code.hpp"

#include <algorithm>
#include <functional>
#include <stdexcept>

namespace fec_bench {

LinearBlockCode::LinearBlockCode(GFMatrix generator)
    : BlockCode(generator.field(), static_cast<int>(generator.cols()),
                static_cast<int>(generator.rows())) {
  generator.rref(&info_set_);
  if (info_set_.size() != generator.rows()) {
    throw std::invalid_argument("the rows of the generator matrix are not independent");
  }
  std::vector<std::size_t> first_k(generator.rows());
  for (std::size_t index = 0; index < first_k.size(); ++index) {
    first_k[index] = index;
  }
  systematic_ =
      generator.select_columns(first_k) == GFMatrix::identity(generator.field(), generator.rows());
  if (!systematic_) {
    info_set_inverse_ = generator.select_columns(info_set_).inverse();
  }
  generator_ = std::move(generator);
}

LinearBlockCode::LinearBlockCode(GaloisField field, int codeword_length, int message_length)
    : BlockCode(field, codeword_length, message_length) {}

std::shared_ptr<LinearBlockCode> LinearBlockCode::from_parity_check(const GFMatrix& parity_check) {
  std::vector<std::size_t> pivots;
  const GFMatrix reduced = parity_check.rref(&pivots);
  // The rref of the null space is systematic whenever the first k columns allow it.
  auto code = std::make_shared<LinearBlockCode>(parity_check.null_space().rref());
  if (pivots.size() == parity_check.rows()) {
    code->parity_check_ = parity_check;
  } else {
    const auto rows = static_cast<std::ptrdiff_t>(pivots.size() * parity_check.cols());
    code->parity_check_ = GFMatrix(parity_check.field(), pivots.size(), parity_check.cols(),
                                   {reduced.data().begin(), reduced.data().begin() + rows});
  }
  return code;
}

std::string LinearBlockCode::name() const {
  return "Linear(" + std::to_string(codeword_length()) + "," + std::to_string(message_length()) +
         ")";
}

const GFMatrix& LinearBlockCode::generator_matrix() const {
  std::call_once(generator_once_, [this] {
    if (!generator_) {
      generator_ = build_generator_matrix();
    }
  });
  return *generator_;
}

const GFMatrix& LinearBlockCode::parity_check_matrix() const {
  std::call_once(parity_check_once_, [this] {
    if (!parity_check_) {
      parity_check_ = build_parity_check_matrix();
    }
  });
  return *parity_check_;
}

GFMatrix LinearBlockCode::build_generator_matrix() const {
  return parity_check_matrix().null_space().rref();
}

GFMatrix LinearBlockCode::build_parity_check_matrix() const {
  const GFMatrix& generator = generator_matrix();
  if (!systematic_) {
    return generator.null_space();
  }
  // G = [I | P]  =>  H = [P^T | I]
  const auto message_count = static_cast<std::size_t>(message_length());
  const auto parity_count = static_cast<std::size_t>(codeword_length() - message_length());
  GFMatrix parity_check(field(), parity_count, message_count + parity_count);
  for (std::size_t row = 0; row < parity_count; ++row) {
    for (std::size_t col = 0; col < message_count; ++col) {
      parity_check(row, col) = generator(col, message_count + row);
    }
    parity_check(row, message_count + row) = 1;
  }
  return parity_check;
}

std::vector<Symbol> LinearBlockCode::encode(std::span<const Symbol> message) const {
  check_word(message, message_length(), "message");
  return generator_matrix().left_multiply(message);
}

std::vector<Symbol> LinearBlockCode::syndrome(std::span<const Symbol> received) const {
  check_word(received, codeword_length(), "received word");
  return parity_check_matrix().multiply(received);
}

bool LinearBlockCode::is_codeword(std::span<const Symbol> word) const {
  const auto syndrome_symbols = syndrome(word);
  return std::all_of(syndrome_symbols.begin(), syndrome_symbols.end(),
                     [](Symbol symbol) { return symbol == 0; });
}

std::vector<Symbol> LinearBlockCode::extract_message(std::span<const Symbol> codeword) const {
  if (systematic_) {
    return {codeword.begin(), codeword.begin() + message_length()};
  }
  std::vector<Symbol> picked;
  for (std::size_t col : info_set_) {
    picked.push_back(codeword[col]);
  }
  return info_set_inverse_->left_multiply(picked);
}

DecodeResult LinearBlockCode::make_result(std::vector<Symbol> word, int corrected,
                                          bool success) const {
  auto message = extract_message(word);
  auto syndrome_symbols = syndrome(word);
  return {std::move(message), std::move(word), corrected, success, std::move(syndrome_symbols)};
}

DecodeResult LinearBlockCode::failure(std::span<const Symbol> received) const {
  return make_result({received.begin(), received.end()}, 0, false);
}

std::uint32_t LinearBlockCode::pack(std::span<const Symbol> syndrome) const {
  std::uint32_t key = 0;
  for (Symbol symbol : syndrome) {
    key = (key << bits_per_symbol()) | symbol;
  }
  return key;
}

void LinearBlockCode::build_coset_table() const {
  const int bits = (codeword_length() - message_length()) * bits_per_symbol();
  if (bits > 20) {
    throw std::invalid_argument(
        "syndrome table decoding needs (codeword_length - message_length) * bits_per_symbol <= 20");
  }
  const GFMatrix& parity_check = parity_check_matrix();

  // One edge per (position, error value): adding it moves between cosets.
  struct Edge {
    std::int32_t position;
    Symbol value;
    std::uint32_t syndrome;
  };

  std::vector<Edge> edges;
  std::vector<Symbol> column(parity_check.rows());
  for (int position = 0; position < codeword_length(); ++position) {
    for (std::uint32_t value = 1; value < field().order(); ++value) {
      for (std::size_t row = 0; row < parity_check.rows(); ++row) {
        column[row] = field().mul(parity_check(row, static_cast<std::size_t>(position)),
                                  static_cast<Symbol>(value));
      }
      edges.push_back({position, static_cast<Symbol>(value), pack(column)});
    }
  }

  // Breadth-first search from the zero syndrome. The depth of a coset is the
  // weight of its lightest error pattern, so each path back is a coset leader.
  std::vector<Coset> table(std::size_t{1} << bits, Coset{-1, 0, 0});
  std::vector<std::uint32_t> queue{0};
  for (std::size_t head = 0; head < queue.size(); ++head) {
    for (const Edge& edge : edges) {
      const std::uint32_t next = queue[head] ^ edge.syndrome;
      if (next == 0 || table[next].position >= 0) {
        continue;
      }
      table[next] = {edge.position, edge.value, queue[head]};
      queue.push_back(next);
    }
  }
  cosets_ = std::move(table);
}

DecodeResult LinearBlockCode::decode(std::span<const Symbol> received) const {
  const auto syndrome_symbols = syndrome(received);
  std::call_once(coset_once_, [this] { build_coset_table(); });

  std::vector<Symbol> word(received.begin(), received.end());
  int corrected = 0;
  for (std::uint32_t key = pack(syndrome_symbols); key != 0;
       key = cosets_[key].parent, ++corrected) {
    word[static_cast<std::size_t>(cosets_[key].position)] ^= cosets_[key].value;
  }
  return make_result(std::move(word), corrected, true);
}

int LinearBlockCode::minimum_distance() const {
  if (message_length() * bits_per_symbol() > 20) {
    throw std::invalid_argument(
        "minimum distance search needs message_length * bits_per_symbol <= 20");
  }
  const GFMatrix& generator = generator_matrix();
  int best = codeword_length();
  // Depth-first over the message symbols, adding scaled rows of G.
  const std::function<void(std::size_t, const std::vector<Symbol>&, bool)> visit =
      [&](std::size_t row, const std::vector<Symbol>& partial, bool nonzero) {
        if (row == generator.rows()) {
          if (nonzero) {
            best = std::min(best, codeword_length() - static_cast<int>(std::count(
                                                          partial.begin(), partial.end(), 0)));
          }
          return;
        }
        visit(row + 1, partial, nonzero);
        std::vector<Symbol> next(partial.size());
        for (std::uint32_t value = 1; value < field().order(); ++value) {
          for (std::size_t col = 0; col < next.size(); ++col) {
            next[col] = partial[col] ^ field().mul(static_cast<Symbol>(value), generator(row, col));
          }
          visit(row + 1, next, true);
        }
      };
  visit(0, std::vector<Symbol>(static_cast<std::size_t>(codeword_length()), 0), false);
  return best;
}

int LinearBlockCode::correctable_errors() const {
  return (minimum_distance() - 1) / 2;
}

}  // namespace fec_bench
