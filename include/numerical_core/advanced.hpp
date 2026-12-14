#pragma once

#include "numerical_core/matrix.hpp"

#include <cstddef>
#include <string>
#include <vector>

namespace numerical_core {

struct PowerResult {
  double eigenvalue = 0.0;
  Vector eigenvector;
  double residual = 0.0;
  std::size_t iterations = 0;
  std::string status;
};

PowerResult power_iteration(const Matrix& matrix, const Vector& initial,
                            double tol = 1e-10,
                            std::size_t max_iter = 1000);

std::string simd_backend();
Matrix gemm(const Matrix& left, const Matrix& right,
            const std::string& backend = "auto", std::size_t threads = 1);

// Converts finite inputs to float, accumulates in float32, and rejects
// unrepresentable inputs or non-finite output values.
std::vector<float> gemm_f32(const Matrix& left, const Matrix& right,
                            std::size_t threads = 1);

}  // namespace numerical_core
