#include "numerical_core/factorization.hpp"

#include <algorithm>
#include <cmath>
#include <limits>
#include <stdexcept>
#include <utility>
#include <vector>

namespace numerical_core {

std::pair<Matrix, Matrix> qr(const Matrix& matrix) {
  matrix.validate_finite();
  const std::size_t m = matrix.rows();
  const std::size_t n = matrix.columns();
  if (m == 0 || n == 0 || m < n) {
    throw std::invalid_argument("QR requires a nonempty matrix with rows >= columns");
  }
  Matrix work = matrix;
  std::vector<Vector> reflectors;
  reflectors.reserve(n);
  double scale = 0.0;
  for (std::size_t row = 0; row < m; ++row) {
    for (std::size_t column = 0; column < n; ++column) {
      scale = std::max(scale, std::abs(matrix(row, column)));
    }
  }
  if (scale == 0.0) throw std::invalid_argument("QR matrix is rank deficient");
  const double threshold = std::numeric_limits<double>::epsilon() *
                           std::max(m, n) * scale * 16.0;

  for (std::size_t k = 0; k < n; ++k) {
    Vector reflector(m - k);
    for (std::size_t row = k; row < m; ++row) reflector[row - k] = work(row, k);
    const double column_norm = scaled_norm(reflector);
    if (column_norm <= threshold) {
      throw std::invalid_argument("QR matrix is rank deficient");
    }
    for (double& value : reflector) value /= column_norm;
    reflector[0] += std::copysign(1.0, reflector[0]);
    const double reflector_norm = scaled_norm(reflector);
    if (reflector_norm == 0.0 || !std::isfinite(reflector_norm)) {
      throw std::invalid_argument("QR matrix is rank deficient");
    }
    for (double& value : reflector) value /= reflector_norm;

    for (std::size_t column = k; column < n; ++column) {
      double projection = 0.0;
      for (std::size_t row = k; row < m; ++row) {
        projection += reflector[row - k] * work(row, column);
      }
      for (std::size_t row = k; row < m; ++row) {
        work(row, column) -= 2.0 * reflector[row - k] * projection;
        if (!std::isfinite(work(row, column))) {
          throw std::overflow_error("QR factorization overflow");
        }
      }
    }
    reflectors.push_back(std::move(reflector));
    const double diagonal = work(k, k);
    if (std::abs(diagonal) <= threshold) {
      throw std::invalid_argument("QR matrix is rank deficient");
    }
    for (std::size_t row = k + 1; row < m; ++row) work(row, k) = 0.0;
  }

  Matrix thin_q(m, n);
  Matrix upper(n, n);
  for (std::size_t i = 0; i < n; ++i) thin_q(i, i) = 1.0;
  for (std::size_t k = n; k-- > 0;) {
    const auto& reflector = reflectors[k];
    for (std::size_t j = k; j < n; ++j) {
      double projection = 0.0;
      for (std::size_t i = k; i < m; ++i) {
        projection += reflector[i - k] * thin_q(i, j);
      }
      for (std::size_t i = k; i < m; ++i) {
        thin_q(i, j) -= 2.0 * reflector[i - k] * projection;
      }
    }
  }
  for (std::size_t row = 0; row < n; ++row) {
    for (std::size_t column = row; column < n; ++column) {
      upper(row, column) = work(row, column);
    }
  }
  thin_q.validate_finite();
  upper.validate_finite();
  return {std::move(thin_q), std::move(upper)};
}

}  // namespace numerical_core
