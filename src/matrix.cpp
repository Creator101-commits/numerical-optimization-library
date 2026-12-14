#include "numerical_core/matrix.hpp"

#include <algorithm>
#include <cmath>
#include <limits>
#include <stdexcept>
#include <string>
#include <utility>

namespace numerical_core {

std::size_t Matrix::checked_size(std::size_t rows, std::size_t columns) {
  if (columns != 0 &&
      rows > std::numeric_limits<std::size_t>::max() / columns) {
    throw std::length_error("matrix dimensions overflow addressable size");
  }
  const std::size_t size = rows * columns;
  if (size > Vector{}.max_size()) {
    throw std::length_error("matrix dimensions exceed vector capacity");
  }
  return size;
}

Matrix::Matrix(std::size_t rows, std::size_t columns)
    : rows_(rows), columns_(columns), values_(checked_size(rows, columns), 0.0) {}

Matrix::Matrix(std::size_t rows, std::size_t columns, Vector values)
    : rows_(rows), columns_(columns), values_(std::move(values)) {
  if (values_.size() != checked_size(rows, columns)) {
    throw std::invalid_argument("matrix data does not match its shape");
  }
  validate_finite();
}

double& Matrix::operator()(std::size_t row, std::size_t column) {
  if (row >= rows_ || column >= columns_) {
    throw std::out_of_range("matrix index out of range");
  }
  return values_[row * columns_ + column];
}

double Matrix::operator()(std::size_t row, std::size_t column) const {
  if (row >= rows_ || column >= columns_) {
    throw std::out_of_range("matrix index out of range");
  }
  return values_[row * columns_ + column];
}

void Matrix::validate_finite() const {
  if (std::any_of(values_.begin(), values_.end(),
                  [](double value) { return !std::isfinite(value); })) {
    throw std::invalid_argument("matrix values must be finite");
  }
}

void validate_finite(const Vector& vector, const char* name) {
  if (std::any_of(vector.begin(), vector.end(),
                  [](double value) { return !std::isfinite(value); })) {
    throw std::invalid_argument(std::string(name) + " values must be finite");
  }
}

Matrix add(const Matrix& left, const Matrix& right) {
  left.validate_finite();
  right.validate_finite();
  if (left.rows() != right.rows() || left.columns() != right.columns()) {
    throw std::invalid_argument("matrix addition requires equal shapes");
  }
  Matrix result(left.rows(), left.columns());
  for (std::size_t i = 0; i < result.values().size(); ++i) {
    result.values()[i] = left.values()[i] + right.values()[i];
    if (!std::isfinite(result.values()[i])) {
      throw std::overflow_error("matrix addition overflow");
    }
  }
  return result;
}

Matrix subtract(const Matrix& left, const Matrix& right) {
  left.validate_finite();
  right.validate_finite();
  if (left.rows() != right.rows() || left.columns() != right.columns()) {
    throw std::invalid_argument("matrix subtraction requires equal shapes");
  }
  Matrix result(left.rows(), left.columns());
  for (std::size_t i = 0; i < result.values().size(); ++i) {
    result.values()[i] = left.values()[i] - right.values()[i];
    if (!std::isfinite(result.values()[i])) {
      throw std::overflow_error("matrix subtraction overflow");
    }
  }
  return result;
}

Matrix operator+(const Matrix& left, const Matrix& right) {
  return add(left, right);
}

Matrix operator-(const Matrix& left, const Matrix& right) {
  return subtract(left, right);
}

Matrix transpose(const Matrix& matrix) {
  matrix.validate_finite();
  Matrix result(matrix.columns(), matrix.rows());
  for (std::size_t row = 0; row < matrix.rows(); ++row) {
    for (std::size_t column = 0; column < matrix.columns(); ++column) {
      result(column, row) = matrix(row, column);
    }
  }
  return result;
}

double dot(const Vector& left, const Vector& right) {
  validate_finite(left, "left vector");
  validate_finite(right, "right vector");
  if (left.size() != right.size()) {
    throw std::invalid_argument("dot product requires equal vector lengths");
  }
  double result = 0.0;
  for (std::size_t i = 0; i < left.size(); ++i) {
    result += left[i] * right[i];
  }
  if (!std::isfinite(result)) throw std::overflow_error("dot product overflow");
  return result;
}

double scaled_norm(const Vector& vector) {
  validate_finite(vector);
  double norm = 0.0;
  for (const double value : vector) norm = std::hypot(norm, value);
  if (!std::isfinite(norm)) throw std::overflow_error("vector norm overflow");
  return norm;
}

Vector matvec(const Matrix& matrix, const Vector& vector) {
  matrix.validate_finite();
  validate_finite(vector);
  if (matrix.columns() != vector.size()) {
    throw std::invalid_argument("matrix-vector dimensions do not match");
  }
  Vector result(matrix.rows(), 0.0);
  for (std::size_t row = 0; row < matrix.rows(); ++row) {
    for (std::size_t column = 0; column < matrix.columns(); ++column) {
      result[row] += matrix(row, column) * vector[column];
    }
    if (!std::isfinite(result[row])) {
      throw std::overflow_error("matrix-vector product overflow");
    }
  }
  return result;
}

Matrix matmul(const Matrix& left, const Matrix& right, bool blocked) {
  left.validate_finite();
  right.validate_finite();
  if (left.columns() != right.rows()) {
    throw std::invalid_argument("matrix multiplication dimensions do not match");
  }
  Matrix result(left.rows(), right.columns());
  if (!blocked) {
    for (std::size_t i = 0; i < left.rows(); ++i) {
      for (std::size_t j = 0; j < right.columns(); ++j) {
        double value = 0.0;
        for (std::size_t k = 0; k < left.columns(); ++k) {
          value += left(i, k) * right(k, j);
        }
        if (!std::isfinite(value)) {
          throw std::overflow_error("matrix multiplication overflow");
        }
        result(i, j) = value;
      }
    }
  } else {
    constexpr std::size_t tile = 32;
    const auto* a = left.values().data();
    const auto* b = right.values().data();
    auto* c = result.values().data();
    const auto inner = left.columns();
    const auto columns = right.columns();
    for (std::size_t i0 = 0; i0 < left.rows(); i0 += tile) {
      const std::size_t i_end = std::min(left.rows(), i0 + tile);
      for (std::size_t k0 = 0; k0 < left.columns(); k0 += tile) {
        const std::size_t k_end = std::min(left.columns(), k0 + tile);
        for (std::size_t j0 = 0; j0 < right.columns(); j0 += tile) {
          const std::size_t j_end = std::min(right.columns(), j0 + tile);
          for (std::size_t i = i0; i < i_end; ++i) {
            for (std::size_t k = k0; k < k_end; ++k) {
              const double left_value = a[i * inner + k];
              const auto* row = b + k * columns;
              auto* destination = c + i * columns;
              for (std::size_t j = j0; j < j_end; ++j) {
                destination[j] += left_value * row[j];
              }
            }
          }
        }
      }
    }
    result.validate_finite();
  }
  return result;
}

}  // namespace numerical_core
