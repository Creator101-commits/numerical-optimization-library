#pragma once

#include "numerical_core/matrix.hpp"

#include <utility>

namespace numerical_core {

struct LUFactorization {
  Matrix permutation;
  Matrix lower;
  Matrix upper;
};

LUFactorization lu(const Matrix& matrix);
std::pair<Matrix, Matrix> qr(const Matrix& matrix);
Matrix cholesky(const Matrix& matrix);

}  // namespace numerical_core
