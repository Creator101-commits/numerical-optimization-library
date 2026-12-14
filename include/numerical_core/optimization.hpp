#pragma once

#include "numerical_core/matrix.hpp"

#include <cstddef>
#include <functional>
#include <string>

namespace numerical_core {

using Objective = std::function<double(const Vector&)>;
using Gradient = std::function<Vector(const Vector&)>;
using Hessian = std::function<Matrix(const Vector&)>;

struct OptimizationResult {
  Vector x;
  double objective = 0.0;
  std::size_t iterations = 0;
  std::size_t evaluations = 0;
  std::size_t gradient_evaluations = 0;
  std::string status;
  double gradient_norm = 0.0;
};

OptimizationResult minimize(const Objective& objective,
                            const Gradient& gradient, const Vector& x0,
                            const std::string& method = "lbfgs",
                            const Hessian& hessian = {}, double step = 1.0,
                            double tol = 1e-7,
                            std::size_t max_iter = 1000,
                            std::size_t max_eval = 20000);

}  // namespace numerical_core
