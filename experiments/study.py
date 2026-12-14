"""Bounded, single-threaded float64 reference study for the native extension."""
import csv
import hashlib
import json
import os
import sys
from pathlib import Path
from time import perf_counter

import matplotlib.pyplot as plt
import numpy as np
from scipy.linalg import hilbert
from scipy.optimize import minimize, rosen, rosen_der, rosen_hess
from scipy.special import expit
from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits, threadpool_info

import numerical_core as nc

OUT = Path(os.environ.get("STUDY_RESULTS", "build/study"))
SEED = 2718
norm = np.linalg.norm


def write(name, rows):
    with (OUT / name).open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def reject(call):
    try:
        call()
    except (ValueError, RuntimeError, ArithmeticError):
        return
    raise AssertionError("invalid input accepted")


def linear(rng):
    reject(lambda: nc.solve([[1, 2], [2, 4]], [1, 2]))
    reject(lambda: nc.qr([[1, 1], [2, 2], [3, 3]]))
    reject(lambda: nc.cholesky([[1, 2], [2, 1]]))
    reject(lambda: nc.cholesky([[1, 1], [0, 1]]))
    reject(lambda: nc.matmul([[1, np.inf]], [[1], [1]]))
    reject(lambda: nc.matmul([[1, 2]], [[1, 2]]))
    a, b = rng.normal(size=(41, 67)), rng.normal(size=(39, 67)).T
    for blocked in [False, True]:
        np.testing.assert_allclose(nc.matmul(a[::-1], b, blocked), a[::-1] @ b, rtol=1e-12, atol=1e-12)
    q = np.linalg.qr(rng.normal(size=(24, 24)))[0]
    systems = {
        "pivot": np.array([[0., 1., 2.], [2., 3., 1.], [1., 0., 3.]]),
        "random": rng.normal(size=(16, 16)) + 6 * np.eye(16),
        "rectangular": rng.normal(size=(37, 13)),
        "near_rank": np.vstack((np.diag([1., .1, 1e-11]), [1., 1., 0.])),
        "spd_10": (q * np.geomspace(1., 10., 24)) @ q.T,
        "spd_1e4": (q * np.geomspace(1., 1e4, 24)) @ q.T,
        "hilbert_6": hilbert(6),
        "hilbert_10": hilbert(10),
    }
    rows, residuals = [], {}
    for family, a in systems.items():
        m, n = a.shape
        truth = rng.normal(size=n)
        b = a @ truth
        kappa = np.linalg.cond(a)
        methods = ["qr"]
        if n == m:
            methods.append("lu")
        if family.startswith(("spd", "hilbert")):
            methods.append("cholesky")
        if family.startswith("spd"):
            methods.append("cg")
        for method in methods:
            reconstruction = orthogonality = None
            if method == "qr":
                q, r = map(np.asarray, nc.qr(a))
                reconstruction = norm(a - q @ r) / norm(a)
                orthogonality = norm(q.T @ q - np.eye(n))
                assert orthogonality < 1e-11
            elif method == "lu":
                p, l, u = map(np.asarray, nc.lu(a))
                reconstruction = norm(p @ a - l @ u) / norm(a)
                assert np.array_equal(p @ p.T, np.eye(m))
            elif method == "cholesky":
                l = np.asarray(nc.cholesky(a))
                reconstruction = norm(a - l @ l.T) / norm(a)
            if method == "cg":
                cg = nc.cg(a, b, tol=1e-11, max_iter=300)
                assert cg["status"] == "converged"
                residuals[family] = list(cg["residuals"])
                x = np.asarray(cg["x"])
            else:
                assert reconstruction < 1e-11
                x = np.asarray(nc.solve(a, b, method))
            x_ref = np.linalg.lstsq(a, b, rcond=None)[0] if m != n else np.linalg.solve(a, b)
            residual = norm(b - a @ x)
            backward = residual / (norm(a, 2) * norm(x) + norm(b))
            forward = norm(x - truth) / norm(truth)
            assert np.isfinite(forward) and backward < 1e-9
            if kappa < 1e5:
                np.testing.assert_allclose(x, x_ref, atol=1e-7, rtol=1e-7)
            rows.append(dict(family=family, method=method, condition=kappa,
                             reconstruction=reconstruction, orthogonality=orthogonality,
                             relative_residual=residual / norm(b), backward_error=backward,
                             forward_error=forward, reference_forward=norm(x_ref - truth) / norm(truth)))
    b = rng.normal(size=37)
    a = systems["rectangular"]
    np.testing.assert_allclose(nc.solve(a, b, "qr"), np.linalg.lstsq(a, b, rcond=None)[0], atol=1e-11)
    (OUT / "cg.json").write_text(json.dumps(residuals))
    write("linear.csv", rows)


def gemm(rng):
    rows, raw = [], []
    for n in (24, 97, 256):
        a, b = rng.normal(size=(2, n, n))
        expected = a @ b
        calls = {"ijk": lambda: nc.matmul(a, b, False), "blocked": lambda: nc.matmul(a, b, True),
                 "numpy": lambda: a @ b}
        for name, call in calls.items():
            value = np.asarray(call())
            np.testing.assert_allclose(value, expected, rtol=1e-11, atol=1e-11)
            times = []
            for rep in range(15):
                t0 = perf_counter()
                result = call()
                dt = perf_counter() - t0
                times.append(dt)
                raw.append(dict(n=n, method=name, trial=rep, seconds=dt))
                del result
            rows.append(dict(n=n, method=name, p50_ms=np.median(times) * 1000,
                             p95_ms=np.percentile(times, 95) * 1000, gflops=2 * n**3 / np.median(times) / 1e9,
                             max_abs_error=np.max(np.abs(value - expected))))
    write("gemm.csv", rows)
    write("timings.csv", raw)


def logistic():
    data = load_breast_cancer()
    # Target 1 means benign in this version of the Wisconsin Diagnostic dataset.
    train, test = train_test_split(np.arange(len(data.target)), stratify=data.target, test_size=.25,
                                   random_state=SEED)
    scaler = StandardScaler().fit(data.data[train])
    x = np.column_stack([np.ones(len(data.target)), scaler.transform(data.data)])
    a, y = x[train], data.target[train]
    penalty = np.full(a.shape[1], .04)
    penalty[0] = 0

    def loss(w):
        z = a @ w
        return np.mean(np.logaddexp(0., z) - y * z) + .5 * np.dot(penalty * w, w)

    def grad(w):
        return a.T @ (expit(a @ w) - y) / len(y) + penalty * w

    def hess(w):
        p = expit(a @ w)
        return (a.T * (p * (1 - p))) @ a / len(y) + np.diag(penalty)

    def held_out(w):
        z = x[test] @ w
        return np.mean(np.logaddexp(0., z) - data.target[test] * z)

    (OUT / "split.json").write_text(json.dumps(dict(train=train.tolist(), test=test.tolist(),
        x_sha256=hashlib.sha256(data.data.tobytes()).hexdigest(),
        y_sha256=hashlib.sha256(data.target.tobytes()).hexdigest())))
    return loss, grad, hess, np.zeros(a.shape[1]), held_out


def optimize():
    d = np.array([1., 4., 10.])
    solution = np.array([.25, -1., .5])
    problems = {
        "quadratic": (lambda x: .5 * np.dot(d * (x - solution), x - solution),
                      lambda x: d * (x - solution), lambda x: np.diag(d), np.zeros(3), None),
        "rosen_a": (rosen, rosen_der, rosen_hess, np.array([-1.2, 1.]), None),
        "rosen_b": (rosen, rosen_der, rosen_hess, np.array([2., 2.]), None),
        "logistic": logistic(),
    }
    checks, rows = [], []
    for problem, (f, grad, hess, start, held_out) in problems.items():
        x = start + np.linspace(-.1, .2, len(start))
        errors = []
        for h in (1e-3, 1e-5, 1e-7):
            diff = np.array([(f(x + h * e) - f(x - h * e)) / (2 * h) for e in np.eye(len(x))])
            errors.append(norm(diff - grad(x)) / max(1., norm(grad(x))))
            checks.append(dict(problem=problem, h=h, relative_error=errors[-1]))
        assert min(errors) < 1e-7
        t0 = perf_counter()
        ref = minimize(f, start, method="L-BFGS-B", jac=grad,
                       options=dict(gtol=1e-7, ftol=1e-15, maxiter=3000, maxfun=20000))
        elapsed = perf_counter() - t0
        assert ref.success and norm(grad(ref.x)) < 1e-4
        optimum = ref.fun if held_out else 0.
        rows.append(dict(problem=problem, method="scipy", step=None, objective=ref.fun,
                         gap=ref.fun - optimum, gradient_norm=norm(grad(ref.x)),
                         iterations=ref.nit, evaluations=ref.nfev, gradient_evaluations=ref.njev,
                         status=ref.message, seconds=elapsed, test_logloss=held_out(ref.x) if held_out else None))
        fixed = .0005 if problem.startswith("rosen") else .1
        for method, step in [("gd", fixed), ("armijo", 1.), ("momentum", fixed),
                             ("adam", .05), ("newton", 1.), ("lbfgs", 1.)]:
            t0 = perf_counter()
            result = nc.minimize(f, grad, start.copy(), method=method, step=step,
                                 hessian=hess if method == "newton" else None,
                                 tol=1e-7, max_iter=3000, max_eval=20000)
            elapsed = perf_counter() - t0
            w = np.asarray(result["x"])
            np.testing.assert_allclose(result["objective"], f(w), atol=1e-12)
            np.testing.assert_allclose(result["gradient_norm"], norm(grad(w)), atol=1e-10)
            if result["status"] == "converged":
                assert norm(grad(w)) <= 1.0001e-7
            if problem == "quadratic":
                np.testing.assert_allclose(w, solution, atol=2e-6)
            if held_out and method in {"newton", "lbfgs"}:
                assert abs(f(w) - ref.fun) < 1e-8 and abs(held_out(w) - held_out(ref.x)) < 1e-5
            rows.append(dict(problem=problem, method=method, step=step, objective=f(w), gap=f(w) - optimum,
                             gradient_norm=norm(grad(w)), iterations=result["iterations"],
                             evaluations=result["evaluations"], gradient_evaluations=result["gradient_evaluations"],
                             status=result["status"], seconds=elapsed, test_logloss=held_out(w) if held_out else None))
    write("gradients.csv", checks)
    write("optimization.csv", rows)


def fixture(path):
    problem = json.loads(path.read_text())
    assert problem["schema_version"] == 1 and problem["problem_type"] == "least_squares"
    assert problem["precision"] == "float64" and problem["regularization"] == 0
    assert problem["objective"] == "sum((Ax-b)^2)"
    a, b = np.array(problem["A"], float), np.array(problem["b"], float)
    assert list(a.shape) == problem["dimensions"] and b.shape == (len(a),)
    x = np.asarray(nc.solve(a, b, "qr"))
    np.testing.assert_allclose(x, problem["expected"], atol=1e-12, rtol=1e-12)
    (OUT / "r_comparison.json").write_text(json.dumps(dict(
        schema_version=1, coefficients=x.tolist(), reference=problem["expected"],
        max_absolute_error=float(np.max(np.abs(x - problem["expected"]))),
        fixture_sha256=hashlib.sha256(path.read_bytes()).hexdigest()), indent=2))


def report(has_fixture):
    def rows(name):
        with (OUT / name).open() as f:
            return list(csv.DictReader(f))
    gemm = rows("gemm.csv")
    linear = rows("linear.csv")
    opt = rows("optimization.csv")
    fig, (ax, bx) = plt.subplots(1, 2, figsize=(10, 4), constrained_layout=True)
    for method, color in zip(("ijk", "blocked", "numpy"), ("#B34822", "#037B76", "#203B5B")):
        series = [r for r in gemm if r["method"] == method]
        ax.plot([int(r["n"]) for r in series], [float(r["gflops"]) for r in series],
                "o-", color=color, label=method)
    ax.set(xlabel="Square dimension", ylabel="Median GFLOP/s", title="End-to-end GEMM")
    ax.legend(frameon=False)
    for key, color in zip(("forward_error", "backward_error"), ("#B34822", "#037B76")):
        bx.scatter([float(r["condition"]) for r in linear], [float(r[key]) for r in linear], color=color,
                   label=key.replace("_", " "), alpha=.7)
    bx.set(xscale="log", yscale="log", xlabel="2-norm condition number", title="Accuracy across systems")
    bx.legend(frameon=False)
    fig.savefig(OUT / "stability.png", dpi=160)
    worst = max(linear, key=lambda r: float(r["forward_error"]))
    lines = ["# Stability and computational cost", "", "![Stability and throughput](stability.png)", "",
             f"Largest relative forward error: {float(worst['forward_error']):.3g} ({worst['family']}, {worst['method']}); normwise backward error: {float(worst['backward_error']):.3g}. Low residual alone does not imply accurate coefficients.", "",
             "Single-thread float64 square GEMM, 15 warm calls. Wall times include binding conversion and allocation; the NumPy baseline need not copy inputs. Throughput counts 2n^3 operations. These are end-to-end results, not isolated kernel speeds.", ""]
    lines.extend(f"- 256 x 256 {r['method']}: p50 {float(r['p50_ms']):.3f} ms, p95 {float(r['p95_ms']):.3f} ms."
                 for r in gemm if r["n"] == "256")
    lines += ["", "## Full-batch optimization", "",
              "Identical starts; squared-gradient methods are not used as reference solvers. Native stopping uses Euclidean gradient norm 1e-7; SciPy also has a function-change test and uses a projected infinity norm. Callback overhead is included. The logistic gap is relative to SciPy, not a known exact minimum.", "",
              "| Problem | Method | Objective gap | Gradient norm | Function calls | Termination |",
              "|---|---|---:|---:|---:|---|"]
    lines.extend(f"| {r['problem']} | {r['method']} | {float(r['gap']):.2g} | {float(r['gradient_norm']):.2g} | {r['evaluations']} | {r['status']} |" for r in opt)
    lines += ["", "Wisconsin Diagnostic Breast Cancer (UCI, via scikit-learn): 25% stratified test, training-only standardization; mean binary log loss plus 0.04/2 times squared weights, excluding intercept. Held-out loss excludes the penalty. No clinical use.", ""]
    lines.extend(f"- {r['method']}: test log loss {float(r['test_logloss']):.7f}." for r in opt if r["test_logloss"])
    if has_fixture:
        comparison = json.loads((OUT / "r_comparison.json").read_text())
        lines += ["", f"R qr.solve vs native Householder QR: max coefficient difference {comparison['max_absolute_error']:.3g}."]
    (OUT / "REPORT.md").write_text("\n".join(lines) + "\n")


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(SEED)
    with threadpool_limits(limits=1):
        (OUT / "threadpools.json").write_text(json.dumps(threadpool_info(), indent=2))
        linear(rng)
        gemm(rng)
        optimize()
        if len(sys.argv) > 1:
            fixture(Path(sys.argv[1]))
        report(len(sys.argv) > 1)
