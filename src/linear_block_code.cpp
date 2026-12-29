#include "fec_bench/linear_block_code.hpp"

#include <algorithm>
#include <functional>
#include <stdexcept>

namespace fec_bench {

LinearBlockCode::LinearBlockCode(GFMatrix g)
    : BlockCode(g.field(), static_cast<int>(g.cols()), static_cast<int>(g.rows())) {
  g.rref(&info_set_);
  if (info_set_.size() != g.rows()) throw std::invalid_argument("the rows of G are not independent");
  std::vector<std::size_t> first_k(g.rows());
  for (std::size_t i = 0; i < first_k.size(); ++i) first_k[i] = i;
  systematic_ = g.select_columns(first_k) == GFMatrix::identity(g.field(), g.rows());
  if (!systematic_) info_set_inverse_ = g.select_columns(info_set_).inverse();
  g_ = std::move(g);
}

LinearBlockCode::LinearBlockCode(GaloisField field, int n, int k) : BlockCode(field, n, k) {}

std::shared_ptr<LinearBlockCode> LinearBlockCode::from_parity_check(const GFMatrix& h) {
  std::vector<std::size_t> pivots;
  const GFMatrix reduced = h.rref(&pivots);
  // The rref of the null space is systematic whenever the first k columns allow it.
  auto code = std::make_shared<LinearBlockCode>(h.null_space().rref());
  if (pivots.size() == h.rows()) {
    code->h_ = h;
  } else {
    const auto rows = static_cast<std::ptrdiff_t>(pivots.size() * h.cols());
    code->h_ = GFMatrix(h.field(), pivots.size(), h.cols(),
                        {reduced.data().begin(), reduced.data().begin() + rows});
  }
  return code;
}

std::string LinearBlockCode::name() const {
  return "Linear(" + std::to_string(n()) + "," + std::to_string(k()) + ")";
}

const GFMatrix& LinearBlockCode::generator_matrix() const {
  std::call_once(g_once_, [this] { if (!g_) g_ = build_generator_matrix(); });
  return *g_;
}

const GFMatrix& LinearBlockCode::parity_check_matrix() const {
  std::call_once(h_once_, [this] { if (!h_) h_ = build_parity_check_matrix(); });
  return *h_;
}

GFMatrix LinearBlockCode::build_generator_matrix() const {
  return parity_check_matrix().null_space().rref();
}

GFMatrix LinearBlockCode::build_parity_check_matrix() const {
  const GFMatrix& g = generator_matrix();
  if (!systematic_) return g.null_space();
  // G = [I | P]  =>  H = [P^T | I]
  const auto k_ = static_cast<std::size_t>(k()), r = static_cast<std::size_t>(n() - k());
  GFMatrix h(field(), r, k_ + r);
  for (std::size_t i = 0; i < r; ++i) {
    for (std::size_t j = 0; j < k_; ++j) h(i, j) = g(j, k_ + i);
    h(i, k_ + i) = 1;
  }
  return h;
}

std::vector<Symbol> LinearBlockCode::encode(std::span<const Symbol> message) const {
  check_word(message, k(), "message");
  return generator_matrix().left_multiply(message);
}

std::vector<Symbol> LinearBlockCode::syndrome(std::span<const Symbol> received) const {
  check_word(received, n(), "received word");
  return parity_check_matrix().multiply(received);
}

bool LinearBlockCode::is_codeword(std::span<const Symbol> word) const {
  const auto s = syndrome(word);
  return std::all_of(s.begin(), s.end(), [](Symbol x) { return x == 0; });
}

std::vector<Symbol> LinearBlockCode::extract_message(std::span<const Symbol> codeword) const {
  if (systematic_) return {codeword.begin(), codeword.begin() + k()};
  std::vector<Symbol> picked;
  for (std::size_t c : info_set_) picked.push_back(codeword[c]);
  return info_set_inverse_->left_multiply(picked);
}

DecodeResult LinearBlockCode::failure(std::span<const Symbol> received) const {
  return {extract_message(received), {received.begin(), received.end()}, 0, false};
}

std::uint32_t LinearBlockCode::pack(std::span<const Symbol> s) const {
  std::uint32_t key = 0;
  for (Symbol x : s) key = (key << bits_per_symbol()) | x;
  return key;
}

void LinearBlockCode::build_coset_table() const {
  const int bits = (n() - k()) * bits_per_symbol();
  if (bits > 20)
    throw std::invalid_argument("syndrome table decoding needs (n-k)*bits_per_symbol <= 20");
  const GFMatrix& h = parity_check_matrix();

  // One edge per (position, error value): adding it moves between cosets.
  struct Edge { std::int32_t position; Symbol value; std::uint32_t syndrome; };
  std::vector<Edge> edges;
  std::vector<Symbol> column(h.rows());
  for (int j = 0; j < n(); ++j)
    for (std::uint32_t v = 1; v < field().order(); ++v) {
      for (std::size_t r = 0; r < h.rows(); ++r)
        column[r] = field().mul(h(r, static_cast<std::size_t>(j)), static_cast<Symbol>(v));
      edges.push_back({j, static_cast<Symbol>(v), pack(column)});
    }

  // Breadth-first search from the zero syndrome. The depth of a coset is the
  // weight of its lightest error pattern, so each path back is a coset leader.
  std::vector<Coset> table(std::size_t{1} << bits, Coset{-1, 0, 0});
  std::vector<std::uint32_t> queue{0};
  for (std::size_t head = 0; head < queue.size(); ++head)
    for (const Edge& e : edges) {
      const std::uint32_t next = queue[head] ^ e.syndrome;
      if (next == 0 || table[next].position >= 0) continue;
      table[next] = {e.position, e.value, queue[head]};
      queue.push_back(next);
    }
  cosets_ = std::move(table);
}

DecodeResult LinearBlockCode::decode(std::span<const Symbol> received) const {
  const auto s = syndrome(received);
  std::call_once(coset_once_, [this] { build_coset_table(); });

  std::vector<Symbol> word(received.begin(), received.end());
  int corrected = 0;
  for (std::uint32_t key = pack(s); key != 0; key = cosets_[key].parent, ++corrected)
    word[static_cast<std::size_t>(cosets_[key].position)] ^= cosets_[key].value;
  auto message = extract_message(word);
  return {std::move(message), std::move(word), corrected, true};
}

int LinearBlockCode::minimum_distance() const {
  if (k() * bits_per_symbol() > 20)
    throw std::invalid_argument("minimum distance search needs k*bits_per_symbol <= 20");
  const GFMatrix& g = generator_matrix();
  int best = n();
  // Depth-first over the message symbols, adding scaled rows of G.
  const std::function<void(std::size_t, const std::vector<Symbol>&, bool)> visit =
      [&](std::size_t row, const std::vector<Symbol>& partial, bool nonzero) {
        if (row == g.rows()) {
          if (nonzero)
            best = std::min(best, n() - static_cast<int>(std::count(partial.begin(), partial.end(), 0)));
          return;
        }
        visit(row + 1, partial, nonzero);
        std::vector<Symbol> next(partial.size());
        for (std::uint32_t v = 1; v < field().order(); ++v) {
          for (std::size_t c = 0; c < next.size(); ++c)
            next[c] = partial[c] ^ field().mul(static_cast<Symbol>(v), g(row, c));
          visit(row + 1, next, true);
        }
      };
  visit(0, std::vector<Symbol>(static_cast<std::size_t>(n()), 0), false);
  return best;
}

int LinearBlockCode::t() const { return (minimum_distance() - 1) / 2; }

}  // namespace fec_bench
