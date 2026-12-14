#include "numerical_core/factorization.hpp"

#include <algorithm>
#include <cmath>
#include <limits>
#include <stdexcept>

namespace numerical_core {

Matrix cholesky(const Matrix& matrix) {
  matrix.validate_finite();
  if (matrix.rows() == 0 || matrix.rows() != matrix.columns()) {
    throw std::invalid_argument("Cholesky requires a nonempty square matrix");
  }
  const std::size_t n = matrix.rows();
  double scale = 0.0;
  for (const double value : matrix.values()) {
    scale = std::max(scale, std::abs(value));
  }
  const double tolerance = std::numeric_limits<double>::epsilon() *
                           std::max<std::size_t>(n, 1) * scale * 16.0;
  for (std::size_t row = 0; row < n; ++row) {
    for (std::size_t column = row + 1; column < n; ++column) {
      if (std::abs(matrix(row, column) - matrix(column, row)) > tolerance) {
        throw std::invalid_argument("Cholesky matrix must be symmetric");
      }
    }
  }
  Matrix lower(n, n);
  for (std::size_t row = 0; row < n; ++row) {
    for (std::size_t column = 0; column <= row; ++column) {
      double value = matrix(row, column);
      for (std::size_t k = 0; k < column; ++k) {
        value -= lower(row, k) * lower(column, k);
      }
      if (row == column) {
        if (!std::isfinite(value) || value <= tolerance) {
          throw std::invalid_argument(
              "Cholesky matrix must be positive definite");
        }
        lower(row, column) = std::sqrt(value);
      } else {
        lower(row, column) = value / lower(column, column);
        if (!std::isfinite(lower(row, column))) {
          throw std::overflow_error("Cholesky factorization overflow");
        }
      }
    }
  }
  return lower;
}

}  // namespace numerical_core
