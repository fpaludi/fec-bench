#include "fec_bench/gf_matrix.hpp"

#include <algorithm>
#include <stdexcept>

namespace fec_bench {

GFMatrix::GFMatrix(GaloisField field, std::size_t rows, std::size_t cols)
    : field_(field), rows_(rows), cols_(cols), data_(rows * cols, 0) {}

GFMatrix::GFMatrix(GaloisField field, std::size_t rows, std::size_t cols, std::vector<Symbol> data)
    : field_(field), rows_(rows), cols_(cols), data_(std::move(data)) {
  if (data_.size() != rows * cols) {
    throw std::invalid_argument("matrix data has the wrong size");
  }
  for (Symbol entry : data_) {
    if (!field_.contains(entry)) {
      throw std::invalid_argument("matrix entry outside the field");
    }
  }
}

GFMatrix GFMatrix::identity(GaloisField field, std::size_t size) {
  GFMatrix out(field, size, size);
  for (std::size_t index = 0; index < size; ++index) {
    out(index, index) = 1;
  }
  return out;
}

GFMatrix GFMatrix::transpose() const {
  GFMatrix out(field_, cols_, rows_);
  for (std::size_t row = 0; row < rows_; ++row) {
    for (std::size_t col = 0; col < cols_; ++col) {
      out(col, row) = (*this)(row, col);
    }
  }
  return out;
}

GFMatrix GFMatrix::select_columns(const std::vector<std::size_t>& cols) const {
  for (std::size_t col : cols) {
    if (col >= cols_) {
      throw std::out_of_range("column " + std::to_string(col) + " of a matrix with " +
                              std::to_string(cols_) + " columns");
    }
  }
  GFMatrix out(field_, rows_, cols.size());
  for (std::size_t row = 0; row < rows_; ++row) {
    for (std::size_t index = 0; index < cols.size(); ++index) {
      out(row, index) = (*this)(row, cols[index]);
    }
  }
  return out;
}

GFMatrix GFMatrix::rref(std::vector<std::size_t>* pivots) const {
  if (pivots) {
    pivots->clear();
  }
  GFMatrix reduced = *this;
  std::size_t lead = 0;
  for (std::size_t col = 0; col < cols_ && lead < rows_; ++col) {
    std::size_t pivot = lead;
    while (pivot < rows_ && reduced(pivot, col) == 0) {
      ++pivot;
    }
    if (pivot == rows_) {
      continue;
    }
    if (pivot != lead) {
      for (std::size_t other_col = 0; other_col < cols_; ++other_col) {
        std::swap(reduced(pivot, other_col), reduced(lead, other_col));
      }
    }
    const Symbol scale = field_.inv(reduced(lead, col));
    for (std::size_t other_col = col; other_col < cols_; ++other_col) {
      reduced(lead, other_col) = field_.mul(reduced(lead, other_col), scale);
    }
    for (std::size_t row = 0; row < rows_; ++row) {
      const Symbol factor = reduced(row, col);
      if (row == lead || factor == 0) {
        continue;
      }
      for (std::size_t other_col = col; other_col < cols_; ++other_col) {
        reduced(row, other_col) ^= field_.mul(factor, reduced(lead, other_col));
      }
    }
    if (pivots) {
      pivots->push_back(col);
    }
    ++lead;
  }
  return reduced;
}

std::size_t GFMatrix::rank() const {
  std::vector<std::size_t> pivots;
  rref(&pivots);
  return pivots.size();
}

GFMatrix GFMatrix::inverse() const {
  if (rows_ != cols_) {
    throw std::invalid_argument("only square matrices have an inverse");
  }
  GFMatrix augmented(field_, rows_, 2 * cols_);
  for (std::size_t row = 0; row < rows_; ++row) {
    for (std::size_t col = 0; col < cols_; ++col) {
      augmented(row, col) = (*this)(row, col);
    }
    augmented(row, cols_ + row) = 1;
  }
  std::vector<std::size_t> pivots;
  const GFMatrix reduced = augmented.rref(&pivots);
  if (rows_ > 0 && pivots.back() != rows_ - 1) {
    throw std::domain_error("matrix is singular");
  }
  std::vector<std::size_t> right(cols_);
  for (std::size_t col = 0; col < cols_; ++col) {
    right[col] = cols_ + col;
  }
  return reduced.select_columns(right);
}

GFMatrix GFMatrix::null_space() const {
  std::vector<std::size_t> pivots;
  const GFMatrix reduced = rref(&pivots);
  GFMatrix basis(field_, cols_ - pivots.size(), cols_);
  std::size_t basis_row = 0;
  for (std::size_t col = 0; col < cols_; ++col) {
    if (std::binary_search(pivots.begin(), pivots.end(), col)) {
      continue;
    }
    basis(basis_row, col) = 1;  // free variable; -a = a in characteristic 2
    for (std::size_t index = 0; index < pivots.size(); ++index) {
      basis(basis_row, pivots[index]) = reduced(index, col);
    }
    ++basis_row;
  }
  return basis;
}

bool GFMatrix::is_zero() const noexcept {
  return std::all_of(data_.begin(), data_.end(), [](Symbol entry) { return entry == 0; });
}

std::vector<Symbol> GFMatrix::multiply(std::span<const Symbol> input) const {
  if (input.size() != cols_) {
    throw std::invalid_argument("vector has the wrong length");
  }
  std::vector<Symbol> output(rows_, 0);
  for (std::size_t row = 0; row < rows_; ++row) {
    const Symbol* entries = data_.data() + row * cols_;
    Symbol sum = 0;
    if (field_.degree() == 1) {  // a product of bits is an AND, much faster than the tables
      for (std::size_t col = 0; col < cols_; ++col) {
        sum ^= entries[col] & input[col];
      }
    } else {
      for (std::size_t col = 0; col < cols_; ++col) {
        sum ^= field_.mul(entries[col], input[col]);
      }
    }
    output[row] = sum;
  }
  return output;
}

std::vector<Symbol> GFMatrix::left_multiply(std::span<const Symbol> input) const {
  if (input.size() != rows_) {
    throw std::invalid_argument("vector has the wrong length");
  }
  std::vector<Symbol> output(cols_, 0);
  for (std::size_t row = 0; row < rows_; ++row) {
    if (input[row] == 0) {
      continue;
    }
    for (std::size_t col = 0; col < cols_; ++col) {
      output[col] ^= field_.mul(input[row], (*this)(row, col));
    }
  }
  return output;
}

GFMatrix operator+(const GFMatrix& left, const GFMatrix& right) {
  require_same_field(left.field_, right.field_);
  if (left.rows_ != right.rows_ || left.cols_ != right.cols_) {
    throw std::invalid_argument("shape mismatch");
  }
  GFMatrix out = left;
  for (std::size_t index = 0; index < out.data_.size(); ++index) {
    out.data_[index] ^= right.data_[index];
  }
  return out;
}

GFMatrix operator*(const GFMatrix& left, const GFMatrix& right) {
  require_same_field(left.field_, right.field_);
  if (left.cols_ != right.rows_) {
    throw std::invalid_argument("shape mismatch");
  }
  GFMatrix out(left.field_, left.rows_, right.cols_);
  for (std::size_t row = 0; row < left.rows_; ++row) {
    for (std::size_t inner = 0; inner < left.cols_; ++inner) {
      const Symbol factor = left(row, inner);
      if (factor == 0) {
        continue;
      }
      for (std::size_t col = 0; col < right.cols_; ++col) {
        out(row, col) ^= left.field_.mul(factor, right(inner, col));
      }
    }
  }
  return out;
}

}  // namespace fec_bench
