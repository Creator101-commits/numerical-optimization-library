# Numerical Optimization Library

> Dense linear algebra, six full-batch optimizers and SIMD matrix kernels in C++20

Can a solver return a tiny residual and still miss the solution? On a **10 by 10 Hilbert matrix**, Cholesky produced a backward error of `4.06e-17` but a relative forward error of `1.29e-5`. This library compares factorization accuracy, optimizer stopping rules and CPU cost against NumPy, SciPy and R.

![Matrix multiplication throughput, solver sensitivity to conditioning, and end-to-end scalar, AVX2 and NumPy timings](image.png)

[Full report](results/REPORT.md) | [Run manifest](results/run_manifest.json) | [Test log](results/run.log) | [Data provenance](results/input_provenance.json)

## Verified results (Colab CPU)

### 1. Conditioning and least squares

Householder QR matched [R's `qr.solve`](results/r_comparison.json) within **8.88e-16** per coefficient. Scaling the third design column by `1e-6` preserved the attainable fitted values but raised the condition number from 3.28 to 1.63 million.

| Method | Relative coefficient error after scaling | Termination |
| :--- | ---: | :--- |
| Householder QR | 4.02e-16 | Direct solve |
| L-BFGS | 4.95e-11 | Converged |
| Armijo gradient descent | 1.00 | Iteration limit |

[Scaled fits](results/least_squares.csv) | [Reconstruction, orthogonality and solve errors](results/linear.csv) | [CG residuals](results/cg.json)

[Power iteration](results/eigen.csv) recovered dominant eigenvalues of +4 and -4 in 33 and 34 iterations. A narrow spectral gap and an opposite-sign tie both reached the 300-step cap. A small residual identifies an eigenpair but cannot establish dominance if the start missed the leading eigenspace.

### 2. Optimizer convergence

On the held-out Wisconsin logistic task, native L-BFGS and SciPy both reached **0.1028845 log loss**. Gradient descent rounded to the same loss but missed the gradient tolerance. Across a quadratic, two Rosenbrock starts and logistic regression, [8 of 24 native runs](results/optimization.csv) exhausted a budget. The [callback study](results/budget_sensitivity.csv) separates evaluations from accepted iterations.

### 3. CPU kernel benchmarks

[15 randomized warm rounds](results/backend_trials.csv) used 256 by 256 float64 matrices and one BLAS thread. Calls include conversion and output allocation. NumPy remained faster than the native kernels.

| Kernel | Workers | p50 | p95 |
| :--- | ---: | ---: | ---: |
| Scalar | 1 | 37.044 ms | 39.867 ms |
| AVX2 | 1 | 12.929 ms | 15.064 ms |
| AVX2 | 2 | **12.608 ms** | 13.162 ms |
| NumPy | 1 | 2.368 ms | 2.430 ms |

The [array API](results/backends.csv) and [list-returning API](results/gemm.csv) have different conversion costs. Compare kernels within each study. ARM64 tests passed under QEMU, a functional check rather than a native speed benchmark. Release, ASan/UBSan and TSan tests passed on Linux.

Wisconsin Diagnostic Breast Cancer data were accessed through scikit-learn. Source: Wolberg, Street and Mangasarian, UCI, [CC BY 4.0](https://doi.org/10.24432/C5DW2B). This is a benchmark dataset, not a clinical tool.

## Architecture

```text
Owned row-major matrix -> pivoted LU / thin QR / Cholesky / CG
                       -> scalar or SIMD tiles -> disjoint row workers
Objective + gradient   -> GD / Armijo / momentum / Adam / Newton / L-BFGS
                       -> accepted steps, evaluation counts and stop reason
```

## Run It

Use a C++20 standard library with `std::jthread`. On macOS, use the recent Xcode toolchain from the `macos-26` runner rather than Xcode 16.4.

The native library requires a C++20 compiler. Build and run its checks:

```sh
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build --parallel 2
ctest --test-dir build --output-on-failure --no-tests=error
cmake --install build --prefix "$PWD/prefix"
```

For the Python module, install the build and study requirements, then configure CMake:

```sh
python -m pip install pybind11==2.13.6 numpy scipy scikit-learn matplotlib threadpoolctl
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release -DBUILD_PYTHON=ON \
  -Dpybind11_DIR="$(python -m pybind11 --cmakedir)"
cmake --build build --parallel 2
PYTHONPATH=build python - <<'PY'
import numerical_core as nc
import numpy as np

A = np.array([[4.0, 1.0], [1.0, 3.0]])
print(nc.solve(A, [1.0, 2.0], method="cholesky"))
print(nc.simd_backend(), nc.gemm(A, A.T, backend="auto", threads=2))
print(nc.gemm_f32(A, A.T))
print(nc.power_iteration(A, [1.0, 1.0]))
result = nc.minimize(lambda x: 0.5 * float(x @ x), lambda x: x,
                     [2.0, -1.0], method="lbfgs")
print(result["status"], result["x"])
PY
```

### Python API

`python -m pip install .` builds a wheel from source for Python 3.10 and newer. `matmul(A, B, blocked=True)` accepts nested lists or NumPy arrays, copies inputs into owned row-major storage and returns Python lists. `gemm` returns an owned float64 array. `gemm_f32` converts checked double inputs and accumulates in float32, returning an owned float32 array. Both array kernels support 1 to 32 threads with disjoint row ranges. Float64 dispatch accepts `auto`, `scalar`, `avx2` and `neon`; unavailable explicit requests fail. Float32 uses automatic dispatch. Tile tails are scalar. GEMM releases the Python GIL after input conversion; optimizer callbacks receive copied NumPy vectors while the GIL remains held.

`lu` returns dense `(P, L, U)` satisfying `P A = L U`. `qr` returns thin `(Q, R)` and rejects rank-deficient inputs. `solve(..., method="qr")` supports full-column-rank least squares; CG is for symmetric positive-definite systems. `power_iteration` reports the signed Rayleigh quotient, residual, iteration count and termination status. It requires a nonzero initial vector and needs a nonzero component in the dominant eigenspace to converge to the dominant eigenvalue.

Inputs are finite doubles. Arithmetic permits zero-sized axes, while factorizations require nonempty matrices meeting their shape and rank conditions. Matrices own their row-major storage, use checked zero-based indices, and return independently owned outputs. Optimizers use full-batch callbacks. Methods are `gd`, `armijo`, `momentum`, `adam`, `newton` with a Hessian callback, and `lbfgs`. Momentum updates `v = 0.9v + g`; Adam uses bias-corrected 0.9/0.999 moments with `eps=1e-8` outside the square root. Armijo halves the step with `c1=1e-4`. Newton falls back to the negative gradient if its Hessian Cholesky solve fails; L-BFGS retains 10 curvature-checked pairs. `max_eval` counts objective and gradient evaluations, not Hessian callbacks. Iterations count accepted steps only, and convergence requires the requested gradient tolerance.

### Reproduce the studies

Run the studies from the project root with Python 3.11 or newer. The scripts need NumPy, SciPy, scikit-learn, Matplotlib and threadpoolctl. The base study writes `build/study/REPORT.md`; the advanced study appends to it.

```sh
PYTHONPATH=build python experiments/study.py
PYTHONPATH=build python experiments/advanced.py
```

To reproduce the cross-language comparison instead, check out the statistical toolkit next to this project and pass its saved R fixture to both scripts:

```sh
fixture=../statistical-computing-toolkit/results/numerical_fixture.json
PYTHONPATH=build python experiments/study.py "$fixture"
PYTHONPATH=build python experiments/advanced.py "$fixture"
```

The C++ library has no dependency on Python packages.

Implementation and experiments were AI-assisted.
