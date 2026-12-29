#pragma once

#include <cstddef>
#include <span>
#include <string>
#include <vector>

#include "fec_bench/galois_field.hpp"

namespace fec_bench {

/// Dense row-major matrix over GF(2^m).
class GFMatrix {
 public:
  GFMatrix(GaloisField field, std::size_t rows, std::size_t cols);
  GFMatrix(GaloisField field, std::size_t rows, std::size_t cols, std::vector<Symbol> data);
  static GFMatrix identity(GaloisField field, std::size_t n);

  const GaloisField& field() const noexcept { return field_; }
  std::size_t rows() const noexcept { return rows_; }
  std::size_t cols() const noexcept { return cols_; }
  Symbol& operator()(std::size_t r, std::size_t c) noexcept { return data_[r * cols_ + c]; }
  Symbol operator()(std::size_t r, std::size_t c) const noexcept { return data_[r * cols_ + c]; }
  std::span<const Symbol> row(std::size_t r) const { return {data_.data() + r * cols_, cols_}; }
  const std::vector<Symbol>& data() const noexcept { return data_; }

  GFMatrix transpose() const;
  GFMatrix select_columns(const std::vector<std::size_t>& cols) const;
  /// Reduced row echelon form; pivot columns go to `pivots` when given.
  GFMatrix rref(std::vector<std::size_t>* pivots = nullptr) const;
  std::size_t rank() const;
  GFMatrix inverse() const;     ///< Throws std::domain_error if singular.
  GFMatrix null_space() const;  ///< Rows are a basis of {x : A x^T = 0}.
  bool is_zero() const noexcept;

  std::vector<Symbol> multiply(std::span<const Symbol> x) const;       ///< A x^T
  std::vector<Symbol> left_multiply(std::span<const Symbol> u) const;  ///< u A

  friend GFMatrix operator+(const GFMatrix& a, const GFMatrix& b);
  friend GFMatrix operator*(const GFMatrix& a, const GFMatrix& b);
  friend bool operator==(const GFMatrix& a, const GFMatrix& b) noexcept {
    return a.field_ == b.field_ && a.rows_ == b.rows_ && a.cols_ == b.cols_ && a.data_ == b.data_;
  }

 private:
  GaloisField field_;
  std::size_t rows_, cols_;
  std::vector<Symbol> data_;
};

}  // namespace fec_bench
