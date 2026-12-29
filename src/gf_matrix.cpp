#include "fec_bench/gf_matrix.hpp"

#include <algorithm>
#include <stdexcept>

namespace fec_bench {

GFMatrix::GFMatrix(GaloisField field, std::size_t rows, std::size_t cols)
    : field_(field), rows_(rows), cols_(cols), data_(rows * cols, 0) {}

GFMatrix::GFMatrix(GaloisField field, std::size_t rows, std::size_t cols, std::vector<Symbol> data)
    : field_(field), rows_(rows), cols_(cols), data_(std::move(data)) {
  if (data_.size() != rows * cols) throw std::invalid_argument("matrix data has the wrong size");
  for (Symbol s : data_)
    if (!field_.contains(s)) throw std::invalid_argument("matrix entry outside the field");
}

GFMatrix GFMatrix::identity(GaloisField field, std::size_t n) {
  GFMatrix out(field, n, n);
  for (std::size_t i = 0; i < n; ++i) out(i, i) = 1;
  return out;
}

GFMatrix GFMatrix::transpose() const {
  GFMatrix out(field_, cols_, rows_);
  for (std::size_t r = 0; r < rows_; ++r)
    for (std::size_t c = 0; c < cols_; ++c) out(c, r) = (*this)(r, c);
  return out;
}

GFMatrix GFMatrix::select_columns(const std::vector<std::size_t>& cols) const {
  GFMatrix out(field_, rows_, cols.size());
  for (std::size_t r = 0; r < rows_; ++r)
    for (std::size_t j = 0; j < cols.size(); ++j) out(r, j) = (*this)(r, cols.at(j));
  return out;
}

GFMatrix GFMatrix::rref(std::vector<std::size_t>* pivots) const {
  if (pivots) pivots->clear();
  GFMatrix a = *this;
  std::size_t lead = 0;
  for (std::size_t c = 0; c < cols_ && lead < rows_; ++c) {
    std::size_t p = lead;
    while (p < rows_ && a(p, c) == 0) ++p;
    if (p == rows_) continue;
    if (p != lead)
      for (std::size_t j = 0; j < cols_; ++j) std::swap(a(p, j), a(lead, j));
    const Symbol scale = field_.inv(a(lead, c));
    for (std::size_t j = c; j < cols_; ++j) a(lead, j) = field_.mul(a(lead, j), scale);
    for (std::size_t r = 0; r < rows_; ++r) {
      const Symbol f = a(r, c);
      if (r == lead || f == 0) continue;
      for (std::size_t j = c; j < cols_; ++j) a(r, j) ^= field_.mul(f, a(lead, j));
    }
    if (pivots) pivots->push_back(c);
    ++lead;
  }
  return a;
}

std::size_t GFMatrix::rank() const {
  std::vector<std::size_t> pivots;
  rref(&pivots);
  return pivots.size();
}

GFMatrix GFMatrix::inverse() const {
  if (rows_ != cols_) throw std::invalid_argument("only square matrices have an inverse");
  GFMatrix augmented(field_, rows_, 2 * cols_);
  for (std::size_t r = 0; r < rows_; ++r) {
    for (std::size_t c = 0; c < cols_; ++c) augmented(r, c) = (*this)(r, c);
    augmented(r, cols_ + r) = 1;
  }
  std::vector<std::size_t> pivots;
  const GFMatrix reduced = augmented.rref(&pivots);
  if (rows_ > 0 && pivots.back() != rows_ - 1) throw std::domain_error("matrix is singular");
  std::vector<std::size_t> right(cols_);
  for (std::size_t c = 0; c < cols_; ++c) right[c] = cols_ + c;
  return reduced.select_columns(right);
}

GFMatrix GFMatrix::null_space() const {
  std::vector<std::size_t> pivots;
  const GFMatrix r = rref(&pivots);
  GFMatrix basis(field_, cols_ - pivots.size(), cols_);
  std::size_t out = 0;
  for (std::size_t c = 0; c < cols_; ++c) {
    if (std::binary_search(pivots.begin(), pivots.end(), c)) continue;
    basis(out, c) = 1;  // free variable; -a = a in characteristic 2
    for (std::size_t i = 0; i < pivots.size(); ++i) basis(out, pivots[i]) = r(i, c);
    ++out;
  }
  return basis;
}

bool GFMatrix::is_zero() const noexcept {
  return std::all_of(data_.begin(), data_.end(), [](Symbol s) { return s == 0; });
}

std::vector<Symbol> GFMatrix::multiply(std::span<const Symbol> x) const {
  if (x.size() != cols_) throw std::invalid_argument("vector has the wrong length");
  std::vector<Symbol> y(rows_, 0);
  for (std::size_t r = 0; r < rows_; ++r)
    for (std::size_t c = 0; c < cols_; ++c) y[r] ^= field_.mul((*this)(r, c), x[c]);
  return y;
}

std::vector<Symbol> GFMatrix::left_multiply(std::span<const Symbol> u) const {
  if (u.size() != rows_) throw std::invalid_argument("vector has the wrong length");
  std::vector<Symbol> y(cols_, 0);
  for (std::size_t r = 0; r < rows_; ++r) {
    if (u[r] == 0) continue;
    for (std::size_t c = 0; c < cols_; ++c) y[c] ^= field_.mul(u[r], (*this)(r, c));
  }
  return y;
}

GFMatrix operator+(const GFMatrix& a, const GFMatrix& b) {
  require_same_field(a.field_, b.field_);
  if (a.rows_ != b.rows_ || a.cols_ != b.cols_) throw std::invalid_argument("shape mismatch");
  GFMatrix out = a;
  for (std::size_t i = 0; i < out.data_.size(); ++i) out.data_[i] ^= b.data_[i];
  return out;
}

GFMatrix operator*(const GFMatrix& a, const GFMatrix& b) {
  require_same_field(a.field_, b.field_);
  if (a.cols_ != b.rows_) throw std::invalid_argument("shape mismatch");
  GFMatrix out(a.field_, a.rows_, b.cols_);
  for (std::size_t r = 0; r < a.rows_; ++r)
    for (std::size_t i = 0; i < a.cols_; ++i) {
      const Symbol f = a(r, i);
      if (f == 0) continue;
      for (std::size_t c = 0; c < b.cols_; ++c) out(r, c) ^= a.field_.mul(f, b(i, c));
    }
  return out;
}

}  // namespace fec_bench
