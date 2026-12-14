# Numerical Optimization Library

C++20 dense linear algebra with Python bindings, six optimizers and threaded matrix multiplication. The kernels select AVX2, NEON or scalar code at runtime.

## Benchmarks

[Matrix multiplication](results/backends.csv) on a Colab CPU: 256 by 256 float64 matrices, 15 warm rounds, one thread. Timings include Python conversion and output allocation.

| Implementation | Median | 95th percentile |
| :--- | ---: | ---: |
| Scalar C++ | 37.044 ms | 39.867 ms |
| AVX2 | 12.929 ms | 15.064 ms |
| NumPy | **2.368 ms** | **2.430 ms** |

AVX2 was **2.9x faster** than scalar C++, but NumPy was still faster. [Householder QR](results/r_comparison.json) matched R's coefficients within `8.88e-16`. L-BFGS matched SciPy's held-out log loss of `0.1028845`, though [8 of 24 optimizer runs](results/optimization.csv) hit their iteration or evaluation limits.

<details>
<summary>View throughput, numerical error and backend comparisons</summary>

![Matrix throughput, solver error by condition number and kernel timings](image.png)

</details>

## Quick start

Use Python 3.10+ and a C++20 standard library with `std::jthread`.

```sh
python -m pip install .
python - <<'PY'
import numerical_core as nc

A = [[4.0, 1.0], [1.0, 3.0]]
print(nc.solve(A, [1.0, 2.0], method="cholesky"))
print(nc.simd_backend(), nc.gemm(A, A))
PY
```

[Full report](results/REPORT.md) | [Build and test commands](.github/workflows/check.yml) | [Run manifest](results/run_manifest.json)

Logistic benchmark: [Wisconsin Diagnostic Breast Cancer](https://doi.org/10.24432/C5DW2B), Wolberg, Street and Mangasarian (UCI, CC BY 4.0).

Implementation and experiments were AI-assisted.
