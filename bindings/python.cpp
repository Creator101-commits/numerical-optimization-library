#include "numerical_core/advanced.hpp"
#include "numerical_core/factorization.hpp"
#include "numerical_core/optimization.hpp"
#include "numerical_core/solvers.hpp"

#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>

#include <cstddef>
#include <limits>
#include <stdexcept>
#include <utility>
#include <vector>

namespace py = pybind11;
using namespace numerical_core;

namespace {

Matrix matrix_from_python(py::handle value) {
  auto array =
      py::array_t<double, py::array::c_style | py::array::forcecast>::ensure(
          value);
  if (!array) throw py::type_error("matrix input must be array-like");
  if (array.ndim() != 2) throw py::value_error("matrix input must be 2-D");
  const auto rows = static_cast<std::size_t>(array.shape(0));
  const auto columns = static_cast<std::size_t>(array.shape(1));
  auto values = array.unchecked<2>();
  Vector copied;
  if (columns != 0 &&
      rows > std::numeric_limits<std::size_t>::max() / columns) {
    throw py::value_error("matrix dimensions overflow");
  }
  copied.reserve(rows * columns);
  for (std::size_t row = 0; row < rows; ++row) {
    for (std::size_t column = 0; column < columns; ++column) {
      copied.push_back(values(static_cast<py::ssize_t>(row),
                              static_cast<py::ssize_t>(column)));
    }
  }
  return Matrix(rows, columns, std::move(copied));
}

Vector vector_from_python(py::handle value) {
  auto array =
      py::array_t<double, py::array::c_style | py::array::forcecast>::ensure(
          value);
  if (!array) throw py::type_error("vector input must be array-like");
  if (array.ndim() != 1) throw py::value_error("vector input must be 1-D");
  auto values = array.unchecked<1>();
  Vector copied(static_cast<std::size_t>(array.shape(0)));
  for (std::size_t i = 0; i < copied.size(); ++i) {
    copied[i] = values(static_cast<py::ssize_t>(i));
  }
  return copied;
}

py::array_t<double> numpy_vector(const Vector& vector) {
  py::array_t<double> array(vector.size());
  auto values = array.mutable_unchecked<1>();
  for (std::size_t i = 0; i < vector.size(); ++i) {
    values(static_cast<py::ssize_t>(i)) = vector[i];
  }
  return array;
}

py::list python_vector(const Vector& vector) {
  py::list result;
  for (double value : vector) result.append(value);
  return result;
}

py::list python_matrix(const Matrix& matrix) {
  py::list result;
  for (std::size_t row = 0; row < matrix.rows(); ++row) {
    py::list current;
    for (std::size_t column = 0; column < matrix.columns(); ++column) {
      current.append(matrix(row, column));
    }
    result.append(std::move(current));
  }
  return result;
}

py::array_t<double> numpy_matrix(const Matrix& matrix) {
  if (matrix.rows() >
          static_cast<std::size_t>(std::numeric_limits<py::ssize_t>::max()) ||
      matrix.columns() >
          static_cast<std::size_t>(std::numeric_limits<py::ssize_t>::max())) {
    throw py::value_error("matrix dimensions exceed NumPy limits");
  }
  py::array_t<double> array(
      {static_cast<py::ssize_t>(matrix.rows()),
       static_cast<py::ssize_t>(matrix.columns())});
  auto values = array.mutable_unchecked<2>();
  for (std::size_t row = 0; row < matrix.rows(); ++row) {
    for (std::size_t column = 0; column < matrix.columns(); ++column) {
      values(static_cast<py::ssize_t>(row),
             static_cast<py::ssize_t>(column)) = matrix(row, column);
    }
  }
  return array;
}

}  // namespace

PYBIND11_MODULE(numerical_core, module) {
  module.doc() =
      "Checked CPU matrix operations, SIMD GEMM, factorizations, Krylov solving, and optimization.";

  module.def(
      "matmul",
      [](py::handle left, py::handle right, bool blocked) {
        return python_matrix(matmul(matrix_from_python(left),
                                    matrix_from_python(right), blocked));
      },
      py::arg("A"), py::arg("B"), py::arg("blocked") = true);

  module.def(
      "power_iteration",
      [](py::handle input, py::handle initial, double tol,
         std::size_t max_iter) {
        const Matrix matrix = matrix_from_python(input);
        const Vector start = vector_from_python(initial);
        const PowerResult result = [&] {
          py::gil_scoped_release release;
          return numerical_core::power_iteration(matrix, start, tol, max_iter);
        }();
        py::dict output;
        output["eigenvalue"] = result.eigenvalue;
        output["eigenvector"] = python_vector(result.eigenvector);
        output["residual"] = result.residual;
        output["iterations"] = result.iterations;
        output["status"] = result.status;
        return output;
      },
      py::arg("A"), py::arg("initial"), py::arg("tol") = 1e-10,
      py::arg("max_iter") = 1000);

  module.def("simd_backend", &numerical_core::simd_backend);

  module.def(
      "gemm",
      [](py::handle left, py::handle right, const std::string& backend,
         std::size_t threads) {
        const Matrix a = matrix_from_python(left);
        const Matrix b = matrix_from_python(right);
        const Matrix product = [&] {
          py::gil_scoped_release release;
          return numerical_core::gemm(a, b, backend, threads);
        }();
        return numpy_matrix(product);
      },
      py::arg("A"), py::arg("B"), py::arg("backend") = "auto",
      py::arg("threads") = 1);

  module.def(
      "gemm_f32",
      [](py::handle left, py::handle right, std::size_t threads) {
        const Matrix a = matrix_from_python(left);
        const Matrix b = matrix_from_python(right);
        if (a.rows() >
                static_cast<std::size_t>(
                    std::numeric_limits<py::ssize_t>::max()) ||
            b.columns() >
                static_cast<std::size_t>(
                    std::numeric_limits<py::ssize_t>::max())) {
          throw py::value_error("matrix dimensions exceed NumPy limits");
        }
        const std::vector<float> product = [&] {
          py::gil_scoped_release release;
          return numerical_core::gemm_f32(a, b, threads);
        }();
        py::array_t<float> array(
            {static_cast<py::ssize_t>(a.rows()),
             static_cast<py::ssize_t>(b.columns())});
        auto values = array.mutable_unchecked<2>();
        for (std::size_t row = 0; row < a.rows(); ++row) {
          for (std::size_t column = 0; column < b.columns(); ++column) {
            values(static_cast<py::ssize_t>(row),
                   static_cast<py::ssize_t>(column)) =
                product[row * b.columns() + column];
          }
        }
        return array;
      },
      py::arg("A"), py::arg("B"), py::arg("threads") = 1);

  module.def("lu", [](py::handle input) {
    const auto factors = numerical_core::lu(matrix_from_python(input));
    return py::make_tuple(python_matrix(factors.permutation),
                          python_matrix(factors.lower),
                          python_matrix(factors.upper));
  });

  module.def("qr", [](py::handle input) {
    const auto [orthogonal, upper] = numerical_core::qr(matrix_from_python(input));
    return py::make_tuple(python_matrix(orthogonal), python_matrix(upper));
  });

  module.def("cholesky", [](py::handle input) {
    return python_matrix(numerical_core::cholesky(matrix_from_python(input)));
  });

  module.def(
      "solve",
      [](py::handle input, py::handle right, const std::string& method) {
        return python_vector(
            numerical_core::solve(matrix_from_python(input),
                                  vector_from_python(right), method));
      },
      py::arg("A"), py::arg("b"), py::arg("method") = "lu");

  module.def(
      "cg",
      [](py::handle input, py::handle right, double tol,
         std::size_t max_iter) {
        const auto result =
            numerical_core::cg(matrix_from_python(input),
                               vector_from_python(right), tol, max_iter);
        py::dict output;
        output["x"] = python_vector(result.x);
        output["status"] = result.status;
        output["iterations"] = result.iterations;
        output["residuals"] = python_vector(result.residuals);
        return output;
      },
      py::arg("A"), py::arg("b"), py::arg("tol") = 1e-10,
      py::arg("max_iter") = 1000);

  module.def(
      "minimize",
      [](py::function objective, py::function gradient, py::handle initial,
         const std::string& method, py::object hessian, double step, double tol,
         std::size_t max_iter, std::size_t max_eval) {
        const Vector x0 = vector_from_python(initial);
        Objective objective_callback =
            [objective = std::move(objective)](const Vector& x) {
              return objective(numpy_vector(x)).cast<double>();
            };
        Gradient gradient_callback =
            [gradient = std::move(gradient)](const Vector& x) {
              return vector_from_python(gradient(numpy_vector(x)));
            };
        Hessian hessian_callback;
        if (!hessian.is_none()) {
          py::function callable = hessian.cast<py::function>();
          hessian_callback =
              [callable = std::move(callable)](const Vector& x) {
                return matrix_from_python(callable(numpy_vector(x)));
              };
        }
        const auto result = numerical_core::minimize(
            objective_callback, gradient_callback, x0, method,
            hessian_callback, step, tol, max_iter, max_eval);
        py::dict output;
        output["x"] = python_vector(result.x);
        output["objective"] = result.objective;
        output["iterations"] = result.iterations;
        output["evaluations"] = result.evaluations;
        output["gradient_evaluations"] = result.gradient_evaluations;
        output["status"] = result.status;
        output["gradient_norm"] = result.gradient_norm;
        return output;
      },
      py::arg("objective"), py::arg("gradient"), py::arg("x0"),
      py::arg("method") = "lbfgs", py::arg("hessian") = py::none(),
      py::arg("step") = 1.0, py::arg("tol") = 1e-7,
      py::arg("max_iter") = 1000, py::arg("max_eval") = 20000);
}
