#include "numerical_core/solvers.hpp"

#include <algorithm>
#include <cmath>
#include <limits>
#include <stdexcept>

namespace numerical_core {
namespace {

void validate_solver_settings(double tol, std::size_t max_iter) {
  if (!std::isfinite(tol) || tol <= 0.0) {
    throw std::invalid_argument("CG tolerance must be positive and finite");
  }
  if (max_iter == 0) {
    throw std::invalid_argument("CG max_iter must be positive");
  }
}

Vector forward_substitution(const Matrix& lower, const Vector& right) {
  const std::size_t n = lower.rows();
  Vector result(n, 0.0);
  for (std::size_t row = 0; row < n; ++row) {
    double value = right[row];
    for (std::size_t column = 0; column < row; ++column) {
      value -= lower(row, column) * result[column];
    }
    if (lower(row, row) == 0.0) {
      throw std::invalid_argument("singular lower-triangular factor");
    }
    result[row] = value / lower(row, row);
    if (!std::isfinite(result[row])) {
      throw std::overflow_error("triangular solve overflow");
    }
  }
  return result;
}

Vector back_substitution(const Matrix& upper, const Vector& right) {
  const std::size_t n = upper.rows();
  Vector result(n, 0.0);
  for (std::size_t offset = 0; offset < n; ++offset) {
    const std::size_t row = n - offset - 1;
    double value = right[row];
    for (std::size_t column = row + 1; column < n; ++column) {
      value -= upper(row, column) * result[column];
    }
    if (upper(row, row) == 0.0) {
      throw std::invalid_argument("singular upper-triangular factor");
    }
    result[row] = value / upper(row, row);
    if (!std::isfinite(result[row])) {
      throw std::overflow_error("triangular solve overflow");
    }
  }
  return result;
}

}  // namespace

CGResult cg(const LinearOperator& operation, const Vector& b, double tol,
            std::size_t max_iter) {
  validate_solver_settings(tol, max_iter);
  validate_finite(b, "right-hand side");
  if (!operation || b.empty()) {
    throw std::invalid_argument("CG requires an operator and nonempty vector");
  }
  CGResult result;
  result.x.assign(b.size(), 0.0);
  Vector residual = b;
  Vector direction = residual;
  double residual_squared = dot(residual, residual);
  const double right_norm = scaled_norm(b);
  const double threshold = tol * right_norm;
  result.residuals.push_back(right_norm);
  if (right_norm == 0.0 || right_norm <= threshold) {
    result.status = "converged";
    return result;
  }

  for (std::size_t iteration = 0; iteration < max_iter; ++iteration) {
    Vector product = operation(direction);
    if (product.size() != b.size()) {
      throw std::invalid_argument("CG operator returned an invalid vector size");
    }
    validate_finite(product, "operator result");
    const double curvature = dot(direction, product);
    if (!std::isfinite(curvature) || curvature <= 0.0) {
      result.status = "not_spd";
      result.iterations = iteration;
      return result;
    }
    const double alpha = residual_squared / curvature;
    if (!std::isfinite(alpha)) {
      result.status = "stalled";
      result.iterations = iteration;
      return result;
    }
    for (std::size_t i = 0; i < b.size(); ++i) {
      result.x[i] += alpha * direction[i];
      residual[i] -= alpha * product[i];
    }
    if (std::any_of(result.x.begin(), result.x.end(),
                    [](double value) { return !std::isfinite(value); }) ||
        std::any_of(residual.begin(), residual.end(),
                    [](double value) { return !std::isfinite(value); })) {
      result.status = "stalled";
      result.iterations = iteration + 1;
      return result;
    }
    const double next_squared = dot(residual, residual);
    const double residual_norm = scaled_norm(residual);
    result.residuals.push_back(residual_norm);
    result.iterations = iteration + 1;
    if (residual_norm <= threshold) {
      result.status = "converged";
      return result;
    }
    const double beta = next_squared / residual_squared;
    if (!std::isfinite(beta)) {
      result.status = "stalled";
      return result;
    }
    for (std::size_t i = 0; i < b.size(); ++i) {
      direction[i] = residual[i] + beta * direction[i];
    }
    residual_squared = next_squared;
  }
  result.status = "max_iter";
  return result;
}

CGResult cg(const Matrix& matrix, const Vector& b, double tol,
            std::size_t max_iter) {
  matrix.validate_finite();
  if (matrix.rows() != matrix.columns() || matrix.rows() != b.size()) {
    throw std::invalid_argument("CG requires a square matrix matching b");
  }
  double scale = 0.0;
  for (const double value : matrix.values()) {
    scale = std::max(scale, std::abs(value));
  }
  const double symmetry_tolerance = std::numeric_limits<double>::epsilon() *
                                    matrix.rows() * scale * 16.0;
  for (std::size_t row = 0; row < matrix.rows(); ++row) {
    for (std::size_t column = row + 1; column < matrix.columns(); ++column) {
      if (std::abs(matrix(row, column) - matrix(column, row)) >
          symmetry_tolerance) {
        throw std::invalid_argument("CG matrix must be symmetric");
      }
    }
  }
  return cg([&matrix](const Vector& vector) { return matvec(matrix, vector); },
            b, tol, max_iter);
}

Vector solve(const Matrix& matrix, const Vector& b, const std::string& method) {
  matrix.validate_finite();
  validate_finite(b, "right-hand side");
  if (method == "lu") {
    if (matrix.rows() != matrix.columns() || b.size() != matrix.rows()) {
      throw std::invalid_argument("LU solve requires a square matrix matching b");
    }
    const auto factorization = lu(matrix);
    const Vector permuted = matvec(factorization.permutation, b);
    const Vector intermediate =
        forward_substitution(factorization.lower, permuted);
    return back_substitution(factorization.upper, intermediate);
  }
  if (method == "cholesky") {
    if (matrix.rows() != matrix.columns() || b.size() != matrix.rows()) {
      throw std::invalid_argument(
          "Cholesky solve requires a square matrix matching b");
    }
    const Matrix lower = cholesky(matrix);
    const Vector intermediate = forward_substitution(lower, b);
    return back_substitution(transpose(lower), intermediate);
  }
  if (method == "qr") {
    if (matrix.rows() != b.size()) {
      throw std::invalid_argument("QR solve requires b to match matrix rows");
    }
    const auto [orthogonal, upper] = qr(matrix);
    Vector projected(upper.rows(), 0.0);
    for (std::size_t column = 0; column < upper.rows(); ++column) {
      for (std::size_t row = 0; row < orthogonal.rows(); ++row) {
        projected[column] += orthogonal(row, column) * b[row];
      }
    }
    validate_finite(projected, "QR projection");
    return back_substitution(upper, projected);
  }
  if (method == "cg") {
    const auto result = cg(matrix, b);
    if (result.status != "converged") {
      throw std::runtime_error("conjugate gradient did not converge: " +
                               result.status);
    }
    return result.x;
  }
  throw std::invalid_argument("method must be 'lu', 'qr', 'cholesky', or 'cg'");
}

}  // namespace numerical_core
