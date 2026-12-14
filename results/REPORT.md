# Stability and computational cost

![Stability and throughput](stability.png)

Largest relative forward error: 1.29e-05 (hilbert_10, cholesky); normwise backward error: 4.06e-17. Low residual alone does not imply accurate coefficients.

Single-thread float64 square GEMM, 15 warm calls. Wall times include binding conversion and allocation; the NumPy baseline need not copy inputs. Throughput counts 2n^3 operations. These are end-to-end results, not isolated kernel speeds.

- 256 x 256 ijk: p50 149.769 ms, p95 158.311 ms.
- 256 x 256 blocked: p50 10.530 ms, p95 10.619 ms.
- 256 x 256 numpy: p50 1.223 ms, p95 1.265 ms.

## Full-batch optimization

Identical starts; squared-gradient methods are not used as reference solvers. Native stopping uses Euclidean gradient norm 1e-7; SciPy also has a function-change test and uses a projected infinity norm. Callback overhead is included. The logistic gap is relative to SciPy, not a known exact minimum.

| Problem | Method | Objective gap | Gradient norm | Function calls | Termination |
|---|---|---:|---:|---:|---|
| quadratic | scipy | 1.4e-21 | 1e-10 | 11 | CONVERGENCE: NORM OF PROJECTED GRADIENT <= PGTOL |
| quadratic | gd | 4.8e-15 | 9.8e-08 | 141 | converged |
| quadratic | armijo | 1.3e-15 | 6.2e-08 | 206 | converged |
| quadratic | momentum | 6.9e-16 | 7.2e-08 | 323 | converged |
| quadratic | adam | 7.5e-16 | 8.2e-08 | 323 | converged |
| quadratic | newton | 1.5e-32 | 5.6e-16 | 2 | converged |
| quadratic | lbfgs | 5.1e-19 | 3.1e-09 | 14 | converged |
| rosen_a | scipy | 1.7e-17 | 3.8e-08 | 45 | CONVERGENCE: NORM OF PROJECTED GRADIENT <= PGTOL |
| rosen_a | gd | 0.16 | 0.52 | 3001 | max_iter |
| rosen_a | armijo | 0.00017 | 0.017 | 18158 | max_eval |
| rosen_a | momentum | 6.8e-07 | 0.00074 | 3001 | max_iter |
| rosen_a | adam | 1.1e-14 | 9.9e-08 | 2651 | converged |
| rosen_a | newton | 3.7e-21 | 4.5e-10 | 29 | converged |
| rosen_a | lbfgs | 1.1e-19 | 1.4e-08 | 699 | converged |
| rosen_b | scipy | 3.2e-18 | 6.7e-08 | 30 | CONVERGENCE: NORM OF PROJECTED GRADIENT <= PGTOL |
| rosen_b | gd | 0.1 | 0.22 | 3001 | max_iter |
| rosen_b | armijo | 0.21 | 0.82 | 18307 | max_eval |
| rosen_b | momentum | 6.8e-07 | 0.00074 | 3001 | max_iter |
| rosen_b | adam | 0.0022 | 0.049 | 3001 | max_iter |
| rosen_b | newton | 1.2e-28 | 1.2e-13 | 21 | converged |
| rosen_b | lbfgs | 5.8e-21 | 1.9e-09 | 65 | converged |
| logistic | scipy | 0 | 5.2e-08 | 19 | CONVERGENCE: NORM OF PROJECTED GRADIENT <= PGTOL |
| logistic | gd | 1.3e-12 | 3e-07 | 3001 | max_iter |
| logistic | armijo | 1.2e-13 | 9.9e-08 | 335 | converged |
| logistic | momentum | 8.9e-15 | 9.9e-08 | 288 | converged |
| logistic | adam | 5.3e-14 | 9.8e-08 | 270 | converged |
| logistic | newton | -2.5e-14 | 1.1e-13 | 8 | converged |
| logistic | lbfgs | 6.7e-14 | 9.7e-08 | 20 | converged |

Wisconsin Diagnostic Breast Cancer (UCI, via scikit-learn): 25% stratified test, training-only standardization; mean binary log loss plus 0.04/2 times squared weights, excluding intercept. Held-out loss excludes the penalty. No clinical use.

- scipy: test log loss 0.1028845.
- gd: test log loss 0.1028845.
- armijo: test log loss 0.1028845.
- momentum: test log loss 0.1028845.
- adam: test log loss 0.1028845.
- newton: test log loss 0.1028845.
- lbfgs: test log loss 0.1028845.

R qr.solve vs native Householder QR: max coefficient difference 8.88e-16.

## Explicit SIMD and parallel kernels

![Backend costs](backends.png)

Runtime dispatch: avx2. No claim is made about unexecuted architectures. Paired inputs, 15 randomized warm rounds, one BLAS thread. These APIs return copied arrays; the earlier GEMM API returns lists. Compare backends within this experiment only.

| Precision | Kernel | Threads | p50 ms | p95 ms | Max error |
|---|---|---:|---:|---:|---:|
| f64 | numpy | 1 | 2.3683 | 2.4304 | 0 |
| f64 | avx2 | 1 | 12.9288 | 15.0638 | 3.2e-14 |
| f64 | scalar | 1 | 37.0435 | 39.8667 | 3.2e-14 |
| f64 | avx2 | 2 | 12.6076 | 13.1617 | 3.2e-14 |
| f64 | scalar | 2 | 37.0067 | 37.8802 | 3.2e-14 |
| f32 | numpy | 1 | 1.1544 | 1.2290 | 0 |
| f32 | blocked32 | 1 | 9.2352 | 9.9428 | 4.6e-05 |
| f32 | blocked32 | 2 | 9.1690 | 9.6869 | 4.6e-05 |

## Failure modes

Power iteration uses the Rayleigh quotient. A residual certifies an eigenpair, not dominance if the initial vector misses the leading eigenspace. The small gap and opposite-sign tie are deliberate stress tests.

- positive: converged after 33 iterations; estimate 4, residual 2.37e-10.
- negative: converged after 34 iterations; estimate -4, residual 3.54e-10.
- small_gap: max_iter after 300 iterations; estimate 3.99954, residual 0.000499.
- tied_magnitude: max_iter after 300 iterations; estimate -3.45765e-13, residual 4.

Scaling the third design column by 1e-6 does not change the exact fitted values. It changes the coefficient scale and the difficulty of minimizing half the residual sum of squares.

- qr: direct, relative coefficient error 4.02e-16.
- lbfgs: converged, relative coefficient error 4.95e-11.
- armijo: max_iter, relative coefficient error 1.

See [budget sensitivity](budget_sensitivity.csv) for matched callback budgets on Rosenbrock, and [full backend results](backends.csv) for odd sizes, precision and threading overhead.
