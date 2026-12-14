#pragma once

#include <cstddef>
#include <span>
#include <vector>

namespace numerical_core {

using Vector = std::vector<double>;

class Matrix {
 public:
  Matrix(std::size_t rows, std::size_t columns);
  Matrix(std::size_t rows, std::size_t columns, Vector values);

  std::size_t rows() const noexcept { return rows_; }
  std::size_t columns() const noexcept { return columns_; }
  const Vector& values() const noexcept { return values_; }
  std::span<double> values() noexcept { return values_; }

  double& operator()(std::size_t row, std::size_t column);
  double operator()(std::size_t row, std::size_t column) const;
  void validate_finite() const;

 private:
  static std::size_t checked_size(std::size_t rows, std::size_t columns);

  std::size_t rows_;
  std::size_t columns_;
  Vector values_;
};

Matrix add(const Matrix& left, const Matrix& right);
Matrix subtract(const Matrix& left, const Matrix& right);
Matrix operator+(const Matrix& left, const Matrix& right);
Matrix operator-(const Matrix& left, const Matrix& right);
Matrix transpose(const Matrix& matrix);
double dot(const Vector& left, const Vector& right);
double scaled_norm(const Vector& vector);
Vector matvec(const Matrix& matrix, const Vector& vector);
Matrix matmul(const Matrix& left, const Matrix& right, bool blocked = true);
void validate_finite(const Vector& vector, const char* name = "vector");

}  // namespace numerical_core
