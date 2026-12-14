#include "numerical_core/factorization.hpp"

#include <algorithm>
#include <cmath>
#include <limits>
#include <stdexcept>

namespace numerical_core {

LUFactorization lu(const Matrix& matrix) {
  matrix.validate_finite();
  if (matrix.rows() == 0 || matrix.rows() != matrix.columns()) {
    throw std::invalid_argument("LU requires a nonempty square matrix");
  }
  const std::size_t n = matrix.rows();
  Matrix upper = matrix;
  Matrix lower(n, n);
  Matrix permutation(n, n);
  double scale = 0.0;
  for (std::size_t row = 0; row < n; ++row) {
    permutation(row, row) = 1.0;
    for (std::size_t column = 0; column < n; ++column) {
      scale = std::max(scale, std::abs(matrix(row, column)));
    }
  }
  if (scale == 0.0) throw std::invalid_argument("LU matrix is singular");
  const double threshold =
      std::numeric_limits<double>::epsilon() * n * scale;

  for (std::size_t pivot_column = 0; pivot_column < n; ++pivot_column) {
    std::size_t pivot_row = pivot_column;
    double pivot_magnitude = std::abs(upper(pivot_row, pivot_column));
    for (std::size_t row = pivot_column + 1; row < n; ++row) {
      const double candidate = std::abs(upper(row, pivot_column));
      if (candidate > pivot_magnitude) {
        pivot_magnitude = candidate;
        pivot_row = row;
      }
    }
    if (pivot_magnitude <= threshold) {
      throw std::invalid_argument("LU matrix is singular or numerically rank deficient");
    }
    if (pivot_row != pivot_column) {
      for (std::size_t column = 0; column < n; ++column) {
        std::swap(upper(pivot_row, column), upper(pivot_column, column));
        std::swap(permutation(pivot_row, column),
                  permutation(pivot_column, column));
      }
      for (std::size_t column = 0; column < pivot_column; ++column) {
        std::swap(lower(pivot_row, column), lower(pivot_column, column));
      }
    }
    lower(pivot_column, pivot_column) = 1.0;
    for (std::size_t row = pivot_column + 1; row < n; ++row) {
      const double multiplier =
          upper(row, pivot_column) / upper(pivot_column, pivot_column);
      if (!std::isfinite(multiplier)) {
        throw std::overflow_error("LU elimination overflow");
      }
      lower(row, pivot_column) = multiplier;
      upper(row, pivot_column) = 0.0;
      for (std::size_t column = pivot_column + 1; column < n; ++column) {
        upper(row, column) -= multiplier * upper(pivot_column, column);
        if (!std::isfinite(upper(row, column))) {
          throw std::overflow_error("LU elimination overflow");
        }
      }
    }
  }
  return {std::move(permutation), std::move(lower), std::move(upper)};
}

}  // namespace numerical_core
