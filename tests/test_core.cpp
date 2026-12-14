#include "numerical_core/advanced.hpp"
#include "numerical_core/factorization.hpp"
#include "numerical_core/optimization.hpp"
#include "numerical_core/solvers.hpp"

#include <cmath>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <string>

namespace {

using numerical_core::Matrix;
using numerical_core::Vector;

void check(bool condition, const std::string& message) {
  if (!condition) throw std::runtime_error(message);
}

void close_to(double actual, double expected, double tolerance = 1e-9) {
  if (!std::isfinite(actual) || std::abs(actual - expected) > tolerance) {
    throw std::runtime_error("numeric result differs from expected value");
  }
}

void matrix_close(const Matrix& actual, const Matrix& expected,
                  double tolerance = 1e-9) {
  check(actual.rows() == expected.rows() &&
            actual.columns() == expected.columns(),
        "matrix dimensions differ");
  for (std::size_t i = 0; i < actual.values().size(); ++i) {
    close_to(actual.values()[i], expected.values()[i], tolerance);
  }
}

template <typename Function>
void expect_error(Function&& function) {
  bool threw = false;
  try {
    function();
  } catch (const std::exception&) {
    threw = true;
  }
  check(threw, "expected an exception");
}

void factorization_checks() {
  const Matrix pivoted(2, 2, {0, 2, 1, 3});
  const auto factors = numerical_core::lu(pivoted);
  matrix_close(numerical_core::matmul(factors.permutation, pivoted, false),
               numerical_core::matmul(factors.lower, factors.upper, false));
  close_to(factors.permutation(0, 1), 1);

  const Matrix rectangular(3, 2, {1, 1, 1, 2, 1, 3});
  const auto [q, r] = numerical_core::qr(rectangular);
  check(q.rows() == 3 && q.columns() == 2 && r.rows() == 2 &&
            r.columns() == 2,
        "QR must return thin Q and square R");
  matrix_close(numerical_core::matmul(q, r), rectangular, 1e-8);
  matrix_close(numerical_core::matmul(numerical_core::transpose(q), q),
               Matrix(2, 2, {1, 0, 0, 1}), 1e-8);

  const Matrix spd(2, 2, {4, 1, 1, 3});
  const Matrix lower = numerical_core::cholesky(spd);
  matrix_close(numerical_core::matmul(lower,
                                       numerical_core::transpose(lower)),
               spd);
  expect_error([] {
    (void)numerical_core::lu(Matrix(2, 2, {1, 2, 2, 4}));
  });
  expect_error([] {
    (void)numerical_core::qr(Matrix(3, 2, {1, 2, 2, 4, 3, 6}));
  });
  expect_error([] {
    (void)numerical_core::cholesky(Matrix(2, 2, {1, 2, 0, 1}));
  });
  expect_error([] {
    (void)numerical_core::cholesky(Matrix(2, 2, {1, 2, 2, 1}));
  });
}

void operation_checks() {
  const Matrix left(2, 3, {1, 2, 3, 4, 5, 6});
  const Matrix right(3, 2, {7, 8, 9, 10, 11, 12});
  const Matrix expected(2, 2, {58, 64, 139, 154});
  matrix_close(numerical_core::matmul(left, right, false), expected);
  matrix_close(numerical_core::matmul(left, right, true), expected);
  const Matrix same(2, 3, {1, 2, 3, 4, 5, 6});
  matrix_close(left + same, Matrix(2, 3, {2, 4, 6, 8, 10, 12}));
  matrix_close(left - same, Matrix(2, 3, {0, 0, 0, 0, 0, 0}));
  expect_error([] {
    (void)numerical_core::matmul(Matrix(2, 3), Matrix(2, 2));
  });
  expect_error([] {
    (void)numerical_core::Matrix(1, 2,
                                 {1, std::numeric_limits<double>::infinity()});
  });
}

void solver_checks() {
  const Matrix spd(2, 2, {4, 1, 1, 3});
  const Vector right{1, 2};
  const Vector expected{1.0 / 11.0, 7.0 / 11.0};
  for (const std::string method : {"lu", "cholesky", "cg"}) {
    const Vector solution = numerical_core::solve(spd, right, method);
    close_to(solution[0], expected[0]);
    close_to(solution[1], expected[1]);
  }
  const auto result = numerical_core::cg(spd, right, 1e-12, 10);
  check(result.status == "converged" && !result.residuals.empty(),
        "CG must report convergence and residual history");
  const auto operator_result = numerical_core::cg(
      [](const Vector& x) { return Vector{4 * x[0], 3 * x[1]}; }, right,
      1e-12, 10);
  check(operator_result.status == "converged",
        "CG must accept a C++ linear-operator callback");
  const auto limited = numerical_core::cg(spd, right, 1e-14, 1);
  check(limited.status == "max_iter",
        "CG iteration limit must not be reported as convergence");
  const auto not_spd = numerical_core::cg(
      Matrix(2, 2, {1, 0, 0, -1}), Vector{1, 1}, 1e-12, 5);
  check(not_spd.status == "not_spd", "CG must reject nonpositive curvature");
  const Matrix least_squares(3, 2, {1, 1, 1, 2, 1, 3});
  const Vector least_squares_rhs{1, 0, -1};
  const Vector fit = numerical_core::solve(least_squares, least_squares_rhs, "qr");
  close_to(fit[0], 2);
  close_to(fit[1], -1);
  expect_error([] {
    (void)numerical_core::solve(Matrix(2, 2, {1, 0, 0, 1}), Vector{1}, "lu");
  });
}

double quadratic(const Vector& x) {
  return 0.5 * x[0] * x[0];
}

Vector quadratic_gradient(const Vector& x) { return {x[0]}; }

void optimization_checks() {
  const auto momentum = numerical_core::minimize(
      quadratic, quadratic_gradient, Vector{1}, "momentum", {}, 0.1, 1e-12, 1,
      10);
  close_to(momentum.x[0], 0.9);
  check(momentum.status == "max_iter",
        "one momentum step below tolerance must be max_iter, not converged");

  const auto adam = numerical_core::minimize(
      quadratic, quadratic_gradient, Vector{1}, "adam", {}, 0.1, 1e-12, 1, 10);
  close_to(adam.x[0], 0.900000001, 2e-9);
  check(adam.status == "max_iter", "Adam terminal state should be explicit");

  const auto gradient_descent = numerical_core::minimize(
      quadratic, quadratic_gradient, Vector{1}, "gd", {}, 0.2, 1e-12, 1, 10);
  close_to(gradient_descent.x[0], 0.8);
  check(gradient_descent.status == "max_iter",
        "fixed-step descent must not claim convergence at its iteration limit");

  const auto converged = numerical_core::minimize(
      quadratic, quadratic_gradient, Vector{1}, "lbfgs", {}, 1.0, 1e-9, 10,
      100);
  check(converged.status == "converged", "L-BFGS should converge on a quadratic");
  close_to(converged.x[0], 0, 1e-8);

  const auto exhausted = numerical_core::minimize(
      quadratic, quadratic_gradient, Vector{1}, "gd", {}, 0.1, 1e-12, 5, 2);
  check(exhausted.status == "max_eval",
        "evaluation exhaustion must not be reported as convergence");
  check(exhausted.iterations == 0, "no budget for any accepted step");
  const auto tiny = numerical_core::minimize(
      quadratic, quadratic_gradient, Vector{1}, "gd", {}, 1e-30, 1e-12, 5,
      40);
  check(tiny.status == "stalled", "unrepresentable update must stall");
  const auto failed_line_search = numerical_core::minimize(
      [](const Vector& x) { return -x[0]; },
      [](const Vector&) { return Vector{1}; }, Vector{0}, "armijo", {}, 1.0,
      1e-12, 2, 100);
  check(failed_line_search.status == "line_search_failed",
        "failed Armijo search must have a non-converged status");
  check(failed_line_search.iterations == 0,
        "rejected searches are not accepted steps");
  expect_error([] {
    (void)numerical_core::minimize(quadratic, quadratic_gradient, Vector{1},
                                   "unknown");
  });
  expect_error([] {
    (void)numerical_core::minimize(quadratic, quadratic_gradient, Vector{1},
                                   "newton");
  });
}

void advanced_gemm_checks() {
  Matrix left(33, 7);
  Matrix right(7, 37);
  for (std::size_t i = 0; i < left.rows(); ++i) {
    for (std::size_t k = 0; k < left.columns(); ++k) {
      left(i, k) = (static_cast<double>((i * 3 + k * 5) % 13) - 6.0) / 7.0;
    }
  }
  for (std::size_t k = 0; k < right.rows(); ++k) {
    for (std::size_t j = 0; j < right.columns(); ++j) {
      right(k, j) =
          (static_cast<double>((k * 7 + j * 2) % 17) - 8.0) / 9.0;
    }
  }

  Matrix reference(left.rows(), right.columns());
  for (std::size_t i = 0; i < left.rows(); ++i) {
    for (std::size_t j = 0; j < right.columns(); ++j) {
      for (std::size_t k = 0; k < left.columns(); ++k) {
        reference(i, j) += left(i, k) * right(k, j);
      }
    }
  }
  const Matrix scalar = numerical_core::gemm(left, right, "scalar", 1);
  const Matrix automatic = numerical_core::gemm(left, right, "auto", 4);
  matrix_close(scalar, reference, 1e-10);
  matrix_close(automatic, reference, 1e-10);
  const std::string backend = numerical_core::simd_backend();
  check(backend == "scalar" || backend == "avx2" || backend == "neon",
        "SIMD backend name must be supported");
  matrix_close(numerical_core::gemm(left, right, backend, 3), reference,
               1e-10);
  const std::string unavailable = backend == "neon" ? "avx2" : "neon";
  expect_error([&] {
    (void)numerical_core::gemm(left, right, unavailable, 1);
  });
  expect_error([&] {
    (void)numerical_core::gemm(left, right, "unknown", 1);
  });
  expect_error([&] { (void)numerical_core::gemm(left, right, "auto", 0); });
  expect_error([&] { (void)numerical_core::gemm(left, right, "auto", 33); });

  const std::vector<float> single =
      numerical_core::gemm_f32(left, right, 4);
  check(single.size() == left.rows() * right.columns(),
        "float32 GEMM must return a contiguous owned result");
  for (std::size_t i = 0; i < single.size(); ++i) {
    check(std::isfinite(single[i]), "float32 GEMM must stay finite");
    close_to(single[i], reference.values()[i], 2e-5);
  }
  expect_error([&] {
    (void)numerical_core::gemm_f32(left, right, 0);
  });

  const Matrix empty_result =
      numerical_core::gemm(Matrix(0, 3), Matrix(3, 0), "auto", 2);
  check(empty_result.rows() == 0 && empty_result.columns() == 0,
        "GEMM must preserve zero dimensions");
  const Matrix zero_inner =
      numerical_core::gemm(Matrix(3, 0), Matrix(0, 4), "scalar", 2);
  matrix_close(zero_inner, Matrix(3, 4));
  expect_error([] {
    (void)numerical_core::gemm(Matrix(1, 1, {1e308}),
                               Matrix(1, 1, {1e308}), "scalar", 1);
  });
  expect_error([] {
    (void)numerical_core::gemm_f32(Matrix(1, 1, {1e100}),
                                   Matrix(1, 1, {1}), 1);
  });
  expect_error([] {
    (void)numerical_core::gemm_f32(Matrix(1, 1, {1e30}),
                                   Matrix(1, 1, {1e30}), 1);
  });
}

void power_iteration_checks() {
  const Matrix negative_dominant(2, 2, {1, 0, 0, -5});
  const auto negative =
      numerical_core::power_iteration(negative_dominant, Vector{1, 1});
  check(negative.status == "converged" && negative.eigenvalue < 0,
        "power iteration must retain the sign of a dominant eigenvalue");
  close_to(negative.eigenvalue, -5, 1e-8);
  check(std::isfinite(negative.residual) &&
            std::isfinite(numerical_core::scaled_norm(negative.eigenvector)),
        "power iteration outputs must be finite");

  const auto nullspace = numerical_core::power_iteration(
      Matrix(2, 2, {2, 0, 0, 0}), Vector{0, 1});
  check(nullspace.status == "breakdown" && nullspace.iterations == 1,
        "a nullspace initialization must report breakdown");
  const auto zero_matrix = numerical_core::power_iteration(
      Matrix(2, 2), Vector{1, 1});
  check(zero_matrix.status == "breakdown" &&
            std::isfinite(zero_matrix.residual),
        "zero matrix multiplication must report finite breakdown");
  const auto repeated = numerical_core::power_iteration(
      Matrix(2, 2, {2, 0, 0, -2}), Vector{1, 1}, 1e-12, 6);
  check(repeated.status == "max_iter" && repeated.iterations == 6 &&
            std::isfinite(repeated.residual),
        "equal-magnitude eigenvalues must respect the iteration cap");

  expect_error([] {
    (void)numerical_core::power_iteration(Matrix(2, 2), Vector{0, 0});
  });
  expect_error([] {
    (void)numerical_core::power_iteration(Matrix(2, 3), Vector{1, 1});
  });
  expect_error([] {
    (void)numerical_core::power_iteration(Matrix(2, 2), Vector{1, 1}, 0);
  });
  expect_error([] {
    (void)numerical_core::power_iteration(Matrix(2, 2), Vector{1, 1}, 1e-8,
                                          0);
  });
}

void run() {
  operation_checks();
  factorization_checks();
  solver_checks();
  optimization_checks();
  advanced_gemm_checks();
  power_iteration_checks();
}

}  // namespace

int main() {
  try {
    run();
    std::cout << "numerical_core checks passed\n";
  } catch (const std::exception& error) {
    std::cerr << "numerical_core checks failed: " << error.what() << '\n';
    return 1;
  }
  return 0;
}
