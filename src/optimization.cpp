#include "numerical_core/optimization.hpp"

#include "numerical_core/solvers.hpp"

#include <algorithm>
#include <cmath>
#include <limits>
#include <stdexcept>
#include <utility>
#include <vector>

namespace numerical_core {
namespace {

Vector negate(const Vector& vector) {
  Vector result(vector.size());
  std::transform(vector.begin(), vector.end(), result.begin(),
                 [](double value) { return -value; });
  return result;
}

Vector scaled_add(const Vector& left, double scale, const Vector& right) {
  if (left.size() != right.size()) {
    throw std::invalid_argument("vector dimensions do not match");
  }
  Vector result(left.size());
  for (std::size_t i = 0; i < left.size(); ++i) {
    result[i] = left[i] + scale * right[i];
  }
  return result;
}

Vector scaled(const Vector& vector, double scale) {
  Vector result(vector.size());
  for (std::size_t i = 0; i < vector.size(); ++i) {
    result[i] = scale * vector[i];
  }
  return result;
}

bool finite_vector(const Vector& vector) {
  return std::all_of(vector.begin(), vector.end(),
                     [](double value) { return std::isfinite(value); });
}

struct LineSearchResult {
  bool accepted = false;
  bool budget_exhausted = false;
  Vector x;
  double value = 0.0;
};

}  // namespace

OptimizationResult minimize(const Objective& objective,
                            const Gradient& gradient, const Vector& x0,
                            const std::string& method,
                            const Hessian& hessian, double step, double tol,
                            std::size_t max_iter, std::size_t max_eval) {
  const std::vector<std::string> methods = {"gd", "armijo", "momentum",
                                             "adam", "newton", "lbfgs"};
  if (std::find(methods.begin(), methods.end(), method) == methods.end()) {
    throw std::invalid_argument("unknown optimization method");
  }
  if (!objective || !gradient) {
    throw std::invalid_argument("objective and gradient callbacks are required");
  }
  validate_finite(x0, "initial point");
  if (x0.empty()) throw std::invalid_argument("initial point must not be empty");
  if (!std::isfinite(step) || step <= 0.0) {
    throw std::invalid_argument("step must be positive and finite");
  }
  if (!std::isfinite(tol) || tol <= 0.0) {
    throw std::invalid_argument("tol must be positive and finite");
  }
  if (max_iter == 0 || max_eval < 2) {
    throw std::invalid_argument("max_iter must be positive and max_eval >= 2");
  }
  if (method == "newton" && !hessian) {
    throw std::invalid_argument("Newton optimization requires a Hessian callback");
  }

  OptimizationResult result;
  result.x = x0;
  std::size_t total_evaluations = 0;
  auto evaluate_objective = [&](const Vector& point, bool reserve_gradient) {
    const std::size_t limit =
        reserve_gradient && max_eval > 0 ? max_eval - 1 : max_eval;
    if (total_evaluations >= limit) {
      throw std::runtime_error("evaluation budget exhausted");
    }
    const double value = objective(point);
    ++result.evaluations;
    ++total_evaluations;
    if (!std::isfinite(value)) {
      throw std::invalid_argument("objective callback must return a finite scalar");
    }
    return value;
  };
  auto evaluate_gradient = [&](const Vector& point) {
    if (total_evaluations >= max_eval) {
      throw std::runtime_error("evaluation budget exhausted");
    }
    Vector value = gradient(point);
    ++result.gradient_evaluations;
    ++total_evaluations;
    if (value.size() != x0.size()) {
      throw std::invalid_argument("gradient callback returned an invalid dimension");
    }
    validate_finite(value, "gradient");
    return value;
  };

  result.objective = evaluate_objective(result.x, false);
  Vector current_gradient = evaluate_gradient(result.x);
  result.gradient_norm = scaled_norm(current_gradient);
  if (result.gradient_norm <= tol) {
    result.status = "converged";
    return result;
  }

  Vector momentum(x0.size(), 0.0);
  Vector first_moment(x0.size(), 0.0);
  Vector second_moment(x0.size(), 0.0);
  std::vector<Vector> s_history;
  std::vector<Vector> y_history;
  std::vector<double> rho_history;
  bool finished = false;

  for (std::size_t iteration = 0; iteration < max_iter; ++iteration) {
    if (total_evaluations >= max_eval) {
      result.status = "max_eval";
      finished = true;
      break;
    }
    if (result.gradient_norm <= tol) {
      result.status = "converged";
      finished = true;
      break;
    }
    Vector direction;
    double search_step = step;
    bool use_line_search =
        method == "armijo" || method == "newton" || method == "lbfgs";
    if (method == "gd" || method == "armijo") {
      direction = negate(current_gradient);
    } else if (method == "momentum") {
      for (std::size_t i = 0; i < momentum.size(); ++i) {
        momentum[i] = 0.9 * momentum[i] + current_gradient[i];
      }
      direction = negate(momentum);
    } else if (method == "adam") {
      const double beta1_correction =
          1.0 - std::pow(0.9, static_cast<double>(iteration + 1));
      const double beta2_correction =
          1.0 - std::pow(0.999, static_cast<double>(iteration + 1));
      for (std::size_t i = 0; i < current_gradient.size(); ++i) {
        first_moment[i] =
            0.9 * first_moment[i] + 0.1 * current_gradient[i];
        second_moment[i] = 0.999 * second_moment[i] +
                           0.001 * current_gradient[i] * current_gradient[i];
      }
      direction.resize(current_gradient.size());
      for (std::size_t i = 0; i < direction.size(); ++i) {
        const double corrected_first = first_moment[i] / beta1_correction;
        const double corrected_second = second_moment[i] / beta2_correction;
        direction[i] =
            -corrected_first / (std::sqrt(corrected_second) + 1e-8);
      }
    } else if (method == "newton") {
      Matrix curvature = hessian(result.x);
      curvature.validate_finite();
      if (curvature.rows() != x0.size() ||
          curvature.columns() != x0.size()) {
        throw std::invalid_argument("Hessian callback returned an invalid shape");
      }
      try {
        direction = negate(solve(curvature, current_gradient, "cholesky"));
      } catch (const std::invalid_argument&) {
        direction = negate(current_gradient);
      }
      if (dot(current_gradient, direction) >= 0.0) {
        direction = negate(current_gradient);
      }
    } else {
      Vector q = current_gradient;
      std::vector<double> alpha(s_history.size(), 0.0);
      for (std::size_t offset = 0; offset < s_history.size(); ++offset) {
        const std::size_t i = s_history.size() - offset - 1;
        alpha[i] = rho_history[i] * dot(s_history[i], q);
        q = scaled_add(q, -alpha[i], y_history[i]);
      }
      double scale = 1.0;
      if (!s_history.empty()) {
        const std::size_t last = s_history.size() - 1;
        const double sy = dot(s_history[last], y_history[last]);
        const double yy = dot(y_history[last], y_history[last]);
        if (yy > 0.0 && std::isfinite(sy / yy)) scale = sy / yy;
      }
      Vector inverse_hessian_gradient = scaled(q, scale);
      for (std::size_t i = 0; i < s_history.size(); ++i) {
        const double beta = rho_history[i] *
                            dot(y_history[i], inverse_hessian_gradient);
        inverse_hessian_gradient =
            scaled_add(inverse_hessian_gradient, alpha[i] - beta, s_history[i]);
      }
      direction = negate(inverse_hessian_gradient);
      if (!finite_vector(direction) ||
          dot(current_gradient, direction) >= 0.0) {
        direction = negate(current_gradient);
      }
    }
    if (!finite_vector(direction)) {
      result.status = "stalled";
      finished = true;
      break;
    }

    Vector next_x;
    double next_value = result.objective;
    bool accepted = false;
    if (use_line_search) {
      double directional_derivative = dot(current_gradient, direction);
      if (!std::isfinite(directional_derivative) ||
          directional_derivative >= 0.0) {
        direction = negate(current_gradient);
        directional_derivative = -dot(current_gradient, current_gradient);
      }
      LineSearchResult search;
      search_step = step;
      for (std::size_t backtrack = 0; backtrack < 80; ++backtrack) {
        if (total_evaluations >= max_eval - 1) {
          search.budget_exhausted = true;
          break;
        }
        Vector candidate = scaled_add(result.x, search_step, direction);
        if (finite_vector(candidate)) {
          const double candidate_value =
              evaluate_objective(candidate, true);
          if (candidate_value <= result.objective +
                                     1e-4 * search_step *
                                         directional_derivative) {
            search.accepted = true;
            search.x = std::move(candidate);
            search.value = candidate_value;
            break;
          }
        }
        search_step *= 0.5;
        if (search_step <= std::numeric_limits<double>::epsilon() * step) break;
      }
      if (!search.accepted) {
        result.status =
            search.budget_exhausted ? "max_eval" : "line_search_failed";
        finished = true;
        break;
      }
      next_x = std::move(search.x);
      next_value = search.value;
      accepted = true;
    } else {
      next_x = scaled_add(result.x, step, direction);
      if (!finite_vector(next_x)) {
        result.status = "stalled";
        finished = true;
        break;
      }
      if (total_evaluations >= max_eval - 1) {
        result.status = "max_eval";
        finished = true;
        break;
      }
      next_value = evaluate_objective(next_x, true);
      accepted = true;
    }

    if (!accepted || total_evaluations >= max_eval) {
      result.status = "max_eval";
      finished = true;
      break;
    }
    Vector next_gradient = evaluate_gradient(next_x);
    Vector displacement(next_x.size());
    Vector gradient_change(next_x.size());
    for (std::size_t i = 0; i < next_x.size(); ++i) {
      displacement[i] = next_x[i] - result.x[i];
      gradient_change[i] = next_gradient[i] - current_gradient[i];
    }
    const bool stalled =
        scaled_norm(displacement) <=
        std::numeric_limits<double>::epsilon() *
            std::max(1.0, scaled_norm(result.x));
    if (method == "lbfgs") {
      const double curvature = dot(displacement, gradient_change);
      const double scale =
          scaled_norm(displacement) * scaled_norm(gradient_change);
      if (std::isfinite(curvature) && std::isfinite(scale) && scale > 0.0 &&
          curvature > 1e-10 * scale) {
        if (s_history.size() == 10) {
          s_history.erase(s_history.begin());
          y_history.erase(y_history.begin());
          rho_history.erase(rho_history.begin());
        }
        s_history.push_back(std::move(displacement));
        y_history.push_back(std::move(gradient_change));
        rho_history.push_back(1.0 / curvature);
      }
    }
    result.x = std::move(next_x);
    result.iterations = iteration + 1;
    result.objective = next_value;
    current_gradient = std::move(next_gradient);
    result.gradient_norm = scaled_norm(current_gradient);
    if (result.gradient_norm <= tol) {
      result.status = "converged";
      finished = true;
      break;
    }
    if (stalled) {
      result.status = "stalled";
      finished = true;
      break;
    }
  }

  if (!finished) {
    result.status =
        result.gradient_norm <= tol ? "converged" : "max_iter";
  }
  return result;
}

}  // namespace numerical_core
