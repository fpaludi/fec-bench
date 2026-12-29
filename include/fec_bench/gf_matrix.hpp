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
  /// Makes a matrix of zeros.
  ///
  /// @param field Field of the entries.
  /// @param rows Number of rows.
  /// @param cols Number of columns.
  GFMatrix(GaloisField field, std::size_t rows, std::size_t cols);

  /// Makes a matrix from its entries.
  ///
  /// @param field Field of the entries.
  /// @param rows Number of rows.
  /// @param cols Number of columns.
  /// @param data The rows * cols entries, one row after another.
  /// @throws std::invalid_argument If the size is wrong or an entry is not in the field.
  GFMatrix(GaloisField field, std::size_t rows, std::size_t cols, std::vector<Symbol> data);

  /// Makes an identity matrix.
  ///
  /// @param field Field of the entries.
  /// @param size Number of rows and columns.
  /// @return The identity matrix.
  static GFMatrix identity(GaloisField field, std::size_t size);

  /// Field of the entries.
  const GaloisField& field() const noexcept { return field_; }

  /// Number of rows.
  std::size_t rows() const noexcept { return rows_; }

  /// Number of columns.
  std::size_t cols() const noexcept { return cols_; }

  /// Entry that can be modified. Neither the indices nor the new value are checked.
  ///
  /// @param row Row index, from 0.
  /// @param col Column index, from 0.
  /// @return A reference to the entry.
  Symbol& operator()(std::size_t row, std::size_t col) noexcept { return data_[row * cols_ + col]; }

  /// Value of an entry. The indices are not checked.
  ///
  /// @param row Row index, from 0.
  /// @param col Column index, from 0.
  /// @return The entry.
  Symbol operator()(std::size_t row, std::size_t col) const noexcept {
    return data_[row * cols_ + col];
  }

  /// View of one row, valid while the matrix is. The index is not checked.
  ///
  /// @param row Row index, from 0.
  /// @return The entries of the row.
  std::span<const Symbol> row(std::size_t row) const { return {data_.data() + row * cols_, cols_}; }

  /// Every entry, one row after another.
  const std::vector<Symbol>& data() const noexcept { return data_; }

  /// Swaps rows and columns.
  ///
  /// @return The transpose.
  GFMatrix transpose() const;

  /// Builds a matrix from some of the columns.
  ///
  /// @param cols Column indices, in the wanted order. They may repeat.
  /// @return The matrix with those columns.
  /// @throws std::out_of_range If an index is too large.
  GFMatrix select_columns(const std::vector<std::size_t>& cols) const;

  /// Reduced row echelon form.
  ///
  /// @param[out] pivots If given, receives the pivot columns in increasing order.
  /// @return The reduced matrix, of the same shape.
  GFMatrix rref(std::vector<std::size_t>* pivots = nullptr) const;

  /// Number of linearly independent rows.
  ///
  /// @return The rank.
  std::size_t rank() const;

  /// Inverse matrix.
  ///
  /// @return The inverse.
  /// @throws std::invalid_argument If the matrix is not square.
  /// @throws std::domain_error If the matrix is singular.
  GFMatrix inverse() const;

  /// Vectors that the matrix maps to zero.
  ///
  /// @return A matrix whose rows are a basis of {x : A x^T = 0}, A being this matrix.
  GFMatrix null_space() const;

  /// True if every entry is zero.
  bool is_zero() const noexcept;

  /// Multiplies by a column vector on the right.
  ///
  /// @param input Vector with one symbol per column.
  /// @return A input^T, with one symbol per row, A being this matrix.
  /// @throws std::invalid_argument If the length is wrong.
  std::vector<Symbol> multiply(std::span<const Symbol> input) const;

  /// Multiplies by a row vector on the left.
  ///
  /// @param input Vector with one symbol per row.
  /// @return input A, with one symbol per column, A being this matrix.
  /// @throws std::invalid_argument If the length is wrong.
  std::vector<Symbol> left_multiply(std::span<const Symbol> input) const;

  /// Sum. Throws std::invalid_argument if the fields or shapes differ.
  friend GFMatrix operator+(const GFMatrix& left, const GFMatrix& right);

  /// Product. Throws std::invalid_argument if the fields differ or the shapes do not
  /// match.
  friend GFMatrix operator*(const GFMatrix& left, const GFMatrix& right);

  /// Matrices are equal if their fields, shapes and entries are.
  friend bool operator==(const GFMatrix& left, const GFMatrix& right) noexcept {
    return left.field_ == right.field_ && left.rows_ == right.rows_ && left.cols_ == right.cols_ &&
           left.data_ == right.data_;
  }

 private:
  GaloisField field_;
  std::size_t rows_, cols_;
  std::vector<Symbol> data_;
};

}  // namespace fec_bench
