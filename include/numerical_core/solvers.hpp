#pragma once

#include "numerical_core/factorization.hpp"

#include <cstddef>
#include <functional>
#include <string>

namespace numerical_core {

using LinearOperator = std::function<Vector(const Vector&)>;

struct CGResult {
  Vector x;
  std::string status;
  std::size_t iterations = 0;
  Vector residuals;
};

CGResult cg(const LinearOperator& operation, const Vector& b,
            double tol = 1e-10, std::size_t max_iter = 1000);
CGResult cg(const Matrix& matrix, const Vector& b, double tol = 1e-10,
            std::size_t max_iter = 1000);
Vector solve(const Matrix& matrix, const Vector& b,
             const std::string& method = "lu");

}  // namespace numerical_core
