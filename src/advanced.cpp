#include "numerical_core/advanced.hpp"

#include <algorithm>
#include <cmath>
#include <limits>
#include <stdexcept>
#include <thread>
#include <utility>

#if (defined(__x86_64__) || defined(__i386__)) && \
    (defined(__GNUC__) || defined(__clang__))
#include <immintrin.h>
#define NUMERICAL_CORE_HAS_AVX2_KERNEL 1
#endif

#if defined(__aarch64__) && defined(__ARM_NEON)
#include <arm_neon.h>
#define NUMERICAL_CORE_HAS_NEON_KERNEL 1
#endif

namespace numerical_core {
namespace {

constexpr std::size_t kTile = 32;
constexpr std::size_t kMaxThreads = 32;

enum class Backend { scalar, avx2, neon };

void validate_threads(std::size_t threads) {
  if (threads == 0 || threads > kMaxThreads) {
    throw std::invalid_argument("threads must be between 1 and 32");
  }
}

std::size_t checked_product(std::size_t rows, std::size_t columns,
                            std::size_t max_size) {
  if (columns != 0 &&
      rows > std::numeric_limits<std::size_t>::max() / columns) {
    throw std::length_error("matrix dimensions overflow");
  }
  const std::size_t size = rows * columns;
  if (size > max_size) {
    throw std::length_error("matrix dimensions exceed vector capacity");
  }
  return size;
}

template <typename T>
std::size_t vector_capacity() {
  return std::vector<T>{}.max_size();
}

#if defined(__GNUC__) && !defined(__clang__)
template <typename T>
__attribute__((optimize("no-tree-vectorize")))
#else
template <typename T>
#endif
void scalar_blocked(const T* left, const T* right, T* output,
                    std::size_t rows, std::size_t columns, std::size_t inner,
                    std::size_t row_begin, std::size_t row_end) {
  (void)rows;
  for (std::size_t i0 = row_begin; i0 < row_end;) {
    const std::size_t i_end = i0 + std::min(kTile, row_end - i0);
    for (std::size_t k0 = 0; k0 < inner;) {
      const std::size_t k_end = k0 + std::min(kTile, inner - k0);
      for (std::size_t j0 = 0; j0 < columns;) {
        const std::size_t j_end = j0 + std::min(kTile, columns - j0);
        for (std::size_t i = i0; i < i_end; ++i) {
          for (std::size_t k = k0; k < k_end; ++k) {
            const T left_value = left[i * inner + k];
            const T* right_row = right + k * columns;
            T* output_row = output + i * columns;
            for (std::size_t j = j0; j < j_end; ++j) {
              output_row[j] += left_value * right_row[j];
            }
          }
        }
        j0 = j_end;
      }
      k0 = k_end;
    }
    i0 = i_end;
  }
}

#if defined(NUMERICAL_CORE_HAS_AVX2_KERNEL)
__attribute__((target("avx2")))
void avx2_blocked(const double* left, const double* right, double* output,
                  std::size_t columns, std::size_t inner,
                  std::size_t row_begin, std::size_t row_end) {
  for (std::size_t i0 = row_begin; i0 < row_end;) {
    const std::size_t i_end = i0 + std::min(kTile, row_end - i0);
    for (std::size_t k0 = 0; k0 < inner;) {
      const std::size_t k_end = k0 + std::min(kTile, inner - k0);
      for (std::size_t j0 = 0; j0 < columns;) {
        const std::size_t j_end = j0 + std::min(kTile, columns - j0);
        for (std::size_t i = i0; i < i_end; ++i) {
          for (std::size_t k = k0; k < k_end; ++k) {
            const __m256d left_value = _mm256_set1_pd(left[i * inner + k]);
            const double* right_row = right + k * columns;
            double* output_row = output + i * columns;
            std::size_t j = j0;
            for (; j_end - j >= 4; j += 4) {
              const __m256d right_values = _mm256_loadu_pd(right_row + j);
              const __m256d output_values = _mm256_loadu_pd(output_row + j);
              const __m256d product = _mm256_mul_pd(left_value, right_values);
              _mm256_storeu_pd(output_row + j,
                               _mm256_add_pd(output_values, product));
            }
            for (; j < j_end; ++j) {
              output_row[j] += left[i * inner + k] * right_row[j];
            }
          }
        }
        j0 = j_end;
      }
      k0 = k_end;
    }
    i0 = i_end;
  }
}

__attribute__((target("avx2")))
void avx2_blocked_f32(const float* left, const float* right, float* output,
                      std::size_t columns, std::size_t inner,
                      std::size_t row_begin, std::size_t row_end) {
  for (std::size_t i0 = row_begin; i0 < row_end;) {
    const std::size_t i_end = i0 + std::min(kTile, row_end - i0);
    for (std::size_t k0 = 0; k0 < inner;) {
      const std::size_t k_end = k0 + std::min(kTile, inner - k0);
      for (std::size_t j0 = 0; j0 < columns;) {
        const std::size_t j_end = j0 + std::min(kTile, columns - j0);
        for (std::size_t i = i0; i < i_end; ++i) {
          for (std::size_t k = k0; k < k_end; ++k) {
            const __m256 left_value = _mm256_set1_ps(left[i * inner + k]);
            const float* right_row = right + k * columns;
            float* output_row = output + i * columns;
            std::size_t j = j0;
            for (; j_end - j >= 8; j += 8) {
              const __m256 right_values = _mm256_loadu_ps(right_row + j);
              const __m256 output_values = _mm256_loadu_ps(output_row + j);
              const __m256 product = _mm256_mul_ps(left_value, right_values);
              _mm256_storeu_ps(output_row + j,
                               _mm256_add_ps(output_values, product));
            }
            for (; j < j_end; ++j) {
              output_row[j] += left[i * inner + k] * right_row[j];
            }
          }
        }
        j0 = j_end;
      }
      k0 = k_end;
    }
    i0 = i_end;
  }
}
#endif

#if defined(NUMERICAL_CORE_HAS_NEON_KERNEL)
void neon_blocked(const double* left, const double* right, double* output,
                  std::size_t columns, std::size_t inner,
                  std::size_t row_begin, std::size_t row_end) {
  for (std::size_t i0 = row_begin; i0 < row_end;) {
    const std::size_t i_end = i0 + std::min(kTile, row_end - i0);
    for (std::size_t k0 = 0; k0 < inner;) {
      const std::size_t k_end = k0 + std::min(kTile, inner - k0);
      for (std::size_t j0 = 0; j0 < columns;) {
        const std::size_t j_end = j0 + std::min(kTile, columns - j0);
        for (std::size_t i = i0; i < i_end; ++i) {
          for (std::size_t k = k0; k < k_end; ++k) {
            const float64x2_t left_value =
                vdupq_n_f64(left[i * inner + k]);
            const double* right_row = right + k * columns;
            double* output_row = output + i * columns;
            std::size_t j = j0;
            for (; j_end - j >= 2; j += 2) {
              const float64x2_t right_values = vld1q_f64(right_row + j);
              const float64x2_t output_values = vld1q_f64(output_row + j);
              const float64x2_t product = vmulq_f64(left_value, right_values);
              vst1q_f64(output_row + j,
                        vaddq_f64(output_values, product));
            }
            for (; j < j_end; ++j) {
              output_row[j] += left[i * inner + k] * right_row[j];
            }
          }
        }
        j0 = j_end;
      }
      k0 = k_end;
    }
    i0 = i_end;
  }
}

void neon_blocked_f32(const float* left, const float* right, float* output,
                      std::size_t columns, std::size_t inner,
                      std::size_t row_begin, std::size_t row_end) {
  for (std::size_t i0 = row_begin; i0 < row_end;) {
    const std::size_t i_end = i0 + std::min(kTile, row_end - i0);
    for (std::size_t k0 = 0; k0 < inner;) {
      const std::size_t k_end = k0 + std::min(kTile, inner - k0);
      for (std::size_t j0 = 0; j0 < columns;) {
        const std::size_t j_end = j0 + std::min(kTile, columns - j0);
        for (std::size_t i = i0; i < i_end; ++i) {
          for (std::size_t k = k0; k < k_end; ++k) {
            const float32x4_t left_value =
                vdupq_n_f32(left[i * inner + k]);
            const float* right_row = right + k * columns;
            float* output_row = output + i * columns;
            std::size_t j = j0;
            for (; j_end - j >= 4; j += 4) {
              const float32x4_t right_values = vld1q_f32(right_row + j);
              const float32x4_t output_values = vld1q_f32(output_row + j);
              const float32x4_t product = vmulq_f32(left_value, right_values);
              vst1q_f32(output_row + j,
                        vaddq_f32(output_values, product));
            }
            for (; j < j_end; ++j) {
              output_row[j] += left[i * inner + k] * right_row[j];
            }
          }
        }
        j0 = j_end;
      }
      k0 = k_end;
    }
    i0 = i_end;
  }
}
#endif

std::string automatic_backend() {
#if defined(NUMERICAL_CORE_HAS_AVX2_KERNEL)
  __builtin_cpu_init();
  if (__builtin_cpu_supports("avx2")) return "avx2";
#endif
#if defined(NUMERICAL_CORE_HAS_NEON_KERNEL)
  return "neon";
#endif
  return "scalar";
}

Backend resolve_backend(const std::string& requested) {
  const std::string selected =
      requested == "auto" ? automatic_backend() : requested;
  if (selected == "scalar") return Backend::scalar;
#if defined(NUMERICAL_CORE_HAS_AVX2_KERNEL)
  if (selected == "avx2") {
    if (automatic_backend() == "avx2") return Backend::avx2;
    throw std::invalid_argument("AVX2 is not supported by this CPU");
  }
#endif
#if defined(NUMERICAL_CORE_HAS_NEON_KERNEL)
  if (selected == "neon") {
    if (automatic_backend() == "neon") return Backend::neon;
    throw std::invalid_argument("NEON is not supported by this CPU");
  }
#endif
  if (requested == "avx2" || requested == "neon") {
    throw std::invalid_argument(requested + " backend is unavailable");
  }
  throw std::invalid_argument("backend must be 'auto', 'scalar', 'avx2', or 'neon'");
}

template <typename Function>
void parallel_rows(std::size_t rows, std::size_t requested_threads,
                   Function&& function) {
  const std::size_t workers_count = std::min(rows, requested_threads);
  if (workers_count <= 1) {
    function(0, rows);
    return;
  }
  std::vector<std::jthread> workers;
  workers.reserve(workers_count);
  const std::size_t base = rows / workers_count;
  const std::size_t extra = rows % workers_count;
  for (std::size_t worker = 0; worker < workers_count; ++worker) {
    const std::size_t begin = worker * base + std::min(worker, extra);
    const std::size_t end = begin + base + (worker < extra ? 1 : 0);
    workers.emplace_back([begin, end, &function] { function(begin, end); });
  }
  for (std::jthread& worker : workers) worker.join();
}

template <typename T>
std::vector<T> convert_inputs(const Matrix& matrix) {
  std::vector<T> converted;
  converted.reserve(matrix.values().size());
  for (double value : matrix.values()) {
    if (value > static_cast<double>(std::numeric_limits<T>::max()) ||
        value < -static_cast<double>(std::numeric_limits<T>::max())) {
      throw std::overflow_error("input value exceeds float32 range");
    }
    const T cast_value = static_cast<T>(value);
    if (!std::isfinite(cast_value)) {
      throw std::overflow_error("input value is not finite in target precision");
    }
    converted.push_back(cast_value);
  }
  return converted;
}

}  // namespace

PowerResult power_iteration(const Matrix& matrix, const Vector& initial,
                            double tol, std::size_t max_iter) {
  matrix.validate_finite();
  validate_finite(initial, "initial vector");
  if (matrix.rows() == 0 || matrix.rows() != matrix.columns()) {
    throw std::invalid_argument("power iteration requires a nonempty square matrix");
  }
  if (initial.size() != matrix.rows()) {
    throw std::invalid_argument("initial vector length must match the matrix");
  }
  if (!std::isfinite(tol) || tol <= 0.0 || max_iter == 0) {
    throw std::invalid_argument("tol and max_iter must be positive");
  }
  const double initial_norm = scaled_norm(initial);
  if (initial_norm == 0.0) {
    throw std::invalid_argument("initial vector must be nonzero");
  }

  PowerResult result;
  result.eigenvector = initial;
  for (double& value : result.eigenvector) value /= initial_norm;
  result.status = "max_iter";

  for (std::size_t iteration = 0; iteration < max_iter; ++iteration) {
    const Vector product = matvec(matrix, result.eigenvector);
    const double product_norm = scaled_norm(product);
    if (product_norm == 0.0) {
      result.eigenvalue = 0.0;
      result.residual = 0.0;
      result.iterations = iteration + 1;
      result.status = "breakdown";
      return result;
    }

    Vector next(product.size());
    for (std::size_t i = 0; i < product.size(); ++i) {
      next[i] = product[i] / product_norm;
    }
    const Vector next_product = matvec(matrix, next);
    const double eigenvalue = dot(next, next_product);
    Vector residual_vector(next.size());
    for (std::size_t i = 0; i < next.size(); ++i) {
      residual_vector[i] = next_product[i] - eigenvalue * next[i];
    }
    const double residual = scaled_norm(residual_vector);
    const double scale = std::max(scaled_norm(next_product),
                                  std::abs(eigenvalue));
    result.eigenvalue = eigenvalue;
    result.eigenvector = std::move(next);
    result.residual = residual;
    result.iterations = iteration + 1;
    if (scale == 0.0) {
      result.status = "breakdown";
      return result;
    }
    if (residual <= tol * scale) {
      result.status = "converged";
      return result;
    }
  }
  return result;
}

std::string simd_backend() { return automatic_backend(); }

Matrix gemm(const Matrix& left, const Matrix& right,
            const std::string& backend, std::size_t threads) {
  left.validate_finite();
  right.validate_finite();
  if (left.columns() != right.rows()) {
    throw std::invalid_argument("matrix multiplication dimensions do not match");
  }
  validate_threads(threads);
  const Backend selected = resolve_backend(backend);
  const std::size_t rows = left.rows();
  const std::size_t columns = right.columns();
  const std::size_t inner = left.columns();
  Matrix result(rows, columns);
  if (rows == 0 || columns == 0 || inner == 0) return result;

  const double* a = left.values().data();
  const double* b = right.values().data();
  double* c = result.values().data();
  parallel_rows(rows, threads, [&](std::size_t begin, std::size_t end) {
    switch (selected) {
      case Backend::scalar:
        scalar_blocked(a, b, c, rows, columns, inner, begin, end);
        break;
      case Backend::avx2:
#if defined(NUMERICAL_CORE_HAS_AVX2_KERNEL)
        avx2_blocked(a, b, c, columns, inner, begin, end);
        break;
#else
        throw std::logic_error("AVX2 kernel was not compiled");
#endif
      case Backend::neon:
#if defined(NUMERICAL_CORE_HAS_NEON_KERNEL)
        neon_blocked(a, b, c, columns, inner, begin, end);
        break;
#else
        throw std::logic_error("NEON kernel was not compiled");
#endif
    }
  });
  result.validate_finite();
  return result;
}

std::vector<float> gemm_f32(const Matrix& left, const Matrix& right,
                            std::size_t threads) {
  left.validate_finite();
  right.validate_finite();
  if (left.columns() != right.rows()) {
    throw std::invalid_argument("matrix multiplication dimensions do not match");
  }
  validate_threads(threads);
  const std::size_t rows = left.rows();
  const std::size_t columns = right.columns();
  const std::size_t inner = left.columns();
  std::vector<float> output(checked_product(rows, columns,
                                            vector_capacity<float>()), 0.0F);
  if (rows == 0 || columns == 0 || inner == 0) return output;
  const std::vector<float> a = convert_inputs<float>(left);
  const std::vector<float> b = convert_inputs<float>(right);
  const Backend backend = resolve_backend("auto");
  parallel_rows(rows, threads, [&](std::size_t begin, std::size_t end) {
    switch (backend) {
      case Backend::scalar:
        scalar_blocked(a.data(), b.data(), output.data(), rows, columns, inner,
                       begin, end);
        break;
      case Backend::avx2:
#if defined(NUMERICAL_CORE_HAS_AVX2_KERNEL)
        avx2_blocked_f32(a.data(), b.data(), output.data(), columns, inner,
                         begin, end);
        break;
#else
        throw std::logic_error("AVX2 kernel was not compiled");
#endif
      case Backend::neon:
#if defined(NUMERICAL_CORE_HAS_NEON_KERNEL)
        neon_blocked_f32(a.data(), b.data(), output.data(), columns, inner,
                         begin, end);
        break;
#else
        throw std::logic_error("NEON kernel was not compiled");
#endif
    }
  });
  if (std::any_of(output.begin(), output.end(),
                  [](float value) { return !std::isfinite(value); })) {
    throw std::overflow_error("float32 matrix multiplication overflow");
  }
  return output;
}

}  // namespace numerical_core
