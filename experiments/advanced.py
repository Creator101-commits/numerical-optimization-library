"""Separate validation and paired measurements for the optional CPU backends."""
import json
import math
import sys
from pathlib import Path
from time import perf_counter

import matplotlib.pyplot as plt
import numpy as np
from scipy.optimize import rosen, rosen_der
from threadpoolctl import threadpool_limits

import numerical_core as nc
from study import OUT, reject, write


def eigen(rng):
    rows = []
    q = np.linalg.qr(rng.standard_normal((12, 12)))[0]
    initial = q @ np.ones(12)
    for name, lead, second, limit in [("positive", 4., 2., 300), ("negative", -4., 2., 300),
                                      ("small_gap", 4., 3.999, 300), ("tied_magnitude", -4., 4., 300)]:
        a = (q * np.r_[lead, second, np.linspace(.1, 1.9, 10)]) @ q.T
        result = nc.power_iteration(a, initial, tol=1e-10, max_iter=limit)
        x = np.asarray(result["eigenvector"])
        lam = result["eigenvalue"]
        actual = np.linalg.norm(a @ x - lam * x)
        ref = np.linalg.eigvalsh(a)
        radius = np.max(np.abs(ref))
        assert math.isclose(np.linalg.norm(x), 1., abs_tol=1e-11)
        assert math.isclose(result["residual"], actual, abs_tol=1e-12)
        if name in {"positive", "negative"}:
            assert result["status"] == "converged" and actual <= 1e-9
            assert math.isclose(lam, lead, abs_tol=1e-9)
        else:
            assert result["status"] == "max_iter"
        rows.append(dict(case=name, lambda_estimate=lam, spectral_radius=radius, residual=actual,
                         iterations=result["iterations"], status=result["status"]))
    reject(lambda: nc.power_iteration(np.eye(3), np.zeros(3)))
    assert nc.power_iteration(np.zeros((2, 2)), [1., 1.])["status"] == "breakdown"
    write("eigen.csv", rows)
    return rows


def gemm(rng):
    raw, rows = [], []
    backend = nc.simd_backend()
    assert backend in {"avx2", "neon", "scalar"}
    for name in {"avx2", "neon", "invalid"} - {backend}:
        reject(lambda: nc.gemm(np.eye(3), np.eye(3), name, 1))
    for shape in [(1, 7, 3), (31, 17, 37), (127, 131, 129), (256, 256, 256), (513, 257, 509)]:
        m, k, n = shape
        a = rng.normal(size=(m, k))[::-1]
        b = rng.normal(size=(n, k)).T
        for precision, dtype in [("f64", np.float64), ("f32", np.float32)]:
            left, right = a.astype(dtype), b.astype(dtype)
            expected = left @ right
            calls = {("numpy", 1): lambda: left @ right}
            for threads in (1, 2):
                if precision == "f64":
                    for variant in sorted({"scalar", backend}):
                        calls[variant, threads] = lambda v=variant, t=threads: nc.gemm(left, right, v, t)
                else:
                    calls["blocked32", threads] = lambda t=threads: nc.gemm_f32(left, right, t)
            timings = {key: [] for key in calls}
            errors = {}
            for key, fn in calls.items():
                actual = fn()
                assert actual.dtype == dtype and actual.shape == (m, n)
                errors[key] = float(np.max(np.abs(actual - expected)))
                # Bound rounding accumulation by dot length and input scale, not by the output near zero.
                bound = 4 * k * np.finfo(dtype).eps * max(1., np.max(np.abs(left) @ np.abs(right)))
                assert errors[key] <= bound
                np.testing.assert_allclose(actual, expected, rtol=1e-5 if dtype == np.float32 else 1e-11,
                                           atol=8e-5 if dtype == np.float32 else 1e-11)
            if precision == "f64":
                np.testing.assert_allclose(nc.gemm(a, b, "auto", 2), expected, rtol=1e-11, atol=1e-11)
            if m == 1:
                continue
            for rep in range(15):
                order = list(calls)
                rng.shuffle(order)
                for key in order:
                    t0 = perf_counter()
                    output = calls[key]()
                    seconds = perf_counter() - t0
                    del output
                    timings[key].append(seconds)
                    raw.append(dict(m=m, k=k, n=n, precision=precision, backend=key[0],
                                    threads=key[1], repetition=rep, seconds=seconds))
            for (name, threads), values in timings.items():
                rows.append(dict(m=m, k=k, n=n, precision=precision, backend=name, threads=threads,
                                 p50_ms=np.median(values) * 1000, p95_ms=np.percentile(values, 95) * 1000,
                                 gflops=2 * m * n * k / np.median(values) / 1e9,
                                 max_abs_error=errors[name, threads]))
    write("backend_trials.csv", raw)
    write("backends.csv", rows)
    return rows, backend


def least_squares(fixture):
    if fixture:
        data = json.loads(Path(fixture).read_text())
        a, y = np.asarray(data["A"], float), np.asarray(data["b"], float)
    else:
        a = np.column_stack([np.ones(8), np.arange(-3, 5), [0, 2, 1, 4, -1, 2, 0, 1]])
        y = np.array([3., 6., 5., 8., 2., 4., 3., 7.])
    rows = []
    for scale in (1., 1e-3, 1e-6):
        x = a * [1., 1., scale]
        reference = np.linalg.lstsq(x, y, rcond=None)[0]

        def value(w):
            return .5 * np.linalg.norm(x @ w - y)**2

        def gradient(w):
            return x.T @ (x @ w - y)

        for method in ("qr", "lbfgs", "armijo"):
            t0 = perf_counter()
            if method == "qr":
                w = np.asarray(nc.solve(x, y, "qr"))
                status, evaluations = "direct", 0
            else:
                result = nc.minimize(value, gradient, np.zeros(x.shape[1]), method=method,
                                     step=1., tol=1e-7, max_iter=1200, max_eval=20000)
                w = np.asarray(result["x"])
                status, evaluations = result["status"], result["evaluations"]
            duration = perf_counter() - t0
            gap = value(w) - value(reference)
            relative = np.linalg.norm(w - reference) / np.linalg.norm(reference)
            if method == "qr":
                assert relative < 1e-9
            if scale == 1 and method == "lbfgs":
                assert abs(gap) < 1e-9
            rows.append(dict(scale=scale, condition=np.linalg.cond(x), method=method, seconds=duration,
                             relative_coefficient_error=relative, loss_gap=gap,
                             gradient_norm=np.linalg.norm(gradient(w)), evaluations=evaluations, status=status))
    write("least_squares.csv", rows)
    return rows


def budget_study():
    # Independent synthetic optimization problem; no further use of the held-out ML set.
    rows = []
    for start in [np.array([-1.2, 1.]), np.array([2., 2.])]:
        for budget in [100, 1000, 10000]:
            for method in ["armijo", "lbfgs"]:
                r = nc.minimize(rosen, rosen_der, start, method=method, max_iter=budget, max_eval=budget)
                calls = r["evaluations"] + r["gradient_evaluations"]
                assert calls <= budget
                rows.append(dict(x0=start[0], y0=start[1], method=method, budget=budget,
                                 calls=calls, loss=r["objective"], gradient_norm=r["gradient_norm"],
                                 status=r["status"]))
    write("budget_sensitivity.csv", rows)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(2929)
    with threadpool_limits(limits=1):
        eig = eigen(rng)
        ls = least_squares(sys.argv[1] if len(sys.argv) > 1 else None)
        bench, backend = gemm(rng)
        budget_study()
    subset = [r for r in bench if r["m"] == 256]
    fig, ax = plt.subplots(figsize=(8, 4), constrained_layout=True)
    labels = [f'{r["precision"]} / {r["backend"]} / {r["threads"]}T' for r in subset]
    ax.barh(labels, [r["p50_ms"] for r in subset],
            color=["#203B5B" if r["backend"] == "numpy" else "#087F75" if r["threads"] == 1
                   else "#B34822" for r in subset])
    ax.set(xlabel="Median end-to-end milliseconds (lower is better)", title="256-square matrix products")
    ax.spines[["top", "right"]].set_visible(False)
    fig.savefig(OUT / "backends.png", dpi=155)
    lines = ["", "## Explicit SIMD and parallel kernels", "", "![Backend costs](backends.png)", "",
             f"Runtime dispatch: {backend}. No claim is made about unexecuted architectures. "
             "Paired inputs, 15 randomized warm rounds, one BLAS thread. These APIs return copied arrays; "
             "the earlier GEMM API returns lists. Compare backends within this experiment only.", "",
             "| Precision | Kernel | Threads | p50 ms | p95 ms | Max error |", "|---|---|---:|---:|---:|---:|"]
    lines += [f"| {r['precision']} | {r['backend']} | {r['threads']} | {r['p50_ms']:.4f} | "
              f"{r['p95_ms']:.4f} | {r['max_abs_error']:.2g} |" for r in subset]
    lines += ["", "## Failure modes", "",
              "Power iteration uses the Rayleigh quotient. A residual certifies an eigenpair, not dominance if the initial vector misses the leading eigenspace. The small gap and opposite-sign tie are deliberate stress tests.", ""]
    lines += [f"- {r['case']}: {r['status']} after {r['iterations']} iterations; "
              f"estimate {r['lambda_estimate']:.6g}, residual {r['residual']:.3g}." for r in eig]
    lines += ["", "Scaling the third design column by 1e-6 does not change the exact fitted values. "
              "It changes the coefficient scale and the difficulty of minimizing half the residual sum of squares.", ""]
    lines += [f"- {r['method']}: {r['status']}, relative coefficient error "
              f"{r['relative_coefficient_error']:.3g}." for r in ls if r["scale"] == 1e-6]
    lines += ["", "See [budget sensitivity](budget_sensitivity.csv) for matched callback budgets on Rosenbrock, "
              "and [full backend results](backends.csv) for odd sizes, precision and threading overhead."]
    with (OUT / "REPORT.md").open("a") as f:
        f.write("\n".join(lines) + "\n")


if __name__ == "__main__":
    main()
