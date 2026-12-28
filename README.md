# Numerical Optimization Library

A C++20 math library with Python bindings for solving linear equations, finding best-fit parameters with six optimizers, and speeding up matrix multiplication.

At runtime, it automatically picks the fastest CPU instructions available (AVX2 on Intel/AMD, NEON on Apple Silicon/ARM, or plain scalar code).

![Matrix speed, solver accuracy, and backend comparison](image.png)

## Benchmarks

[Matrix multiplication](results/backends.csv) on a Colab CPU using 256 x 256 float64 matrices (15 warm runs, 1 thread, including Python conversion):

| Version | Median time | 95th percentile |
| :--- | ---: | ---: |
| Plain C++ (scalar) | 37.044 ms | 39.867 ms |
| C++ with AVX2 | 12.929 ms | 15.064 ms |
| NumPy | **2.368 ms** | **2.430 ms** |

- **Speed vs NumPy:** Hand-written AVX2 code was **2.9x faster** than plain C++, while NumPy (backed by heavily tuned BLAS) was still faster.
- **Math accuracy:** Householder QR matched R's answers within `8.88e-16` ([check](results/r_comparison.json)). L-BFGS matched SciPy's test log loss of `0.1028845` on the breast-cancer dataset, while [8 of 24](results/optimization.csv) harder optimizer runs stopped early at their step limit (kept in the results, not hidden).

## Run it

Requires Python 3.10+ and a C++20 compiler with `std::jthread`.

```sh
python -m pip install .
python - <<'PY'
import numerical_core as nc

A = [[4.0, 1.0], [1.0, 3.0]]
print(nc.solve(A, [1.0, 2.0], method="cholesky"))
print(nc.simd_backend(), nc.gemm(A, A))
PY
```

[Full report](results/REPORT.md) | [Build and test workflow](.github/workflows/check.yml) | [Run manifest](results/run_manifest.json)

Logistic benchmark data: [Wisconsin Diagnostic Breast Cancer](https://doi.org/10.24432/C5DW2B) (UCI, CC BY 4.0). Implementation and experiments were AI-assisted.
