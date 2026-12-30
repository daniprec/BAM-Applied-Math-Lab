"""Step-by-step checks for the Session 3 lab.

Usage (from the folder that holds lab03.py):

    uv run python checks.py        run every step in order, stop at the first one that fails
    uv run python checks.py 3      run step 3 only

In a notebook or an interactive session:

    from checks import check
    check(3)

A check tells you what it tested, what it got, and what it expected. It never
shows the solution.
"""

from __future__ import annotations

import importlib
import os
import sys
import traceback

import numpy as np

MODULE = os.environ.get(
    "LAB_MODULE", "lab03"
)  # the instructor switches this to the solution


class CheckFailed(Exception):
    """A check did not pass. The message says what was tested."""


def expect(condition: bool, message: str) -> None:
    if not condition:
        raise CheckFailed(message)


def close(got, want, tol=1e-6) -> bool:
    return bool(
        np.all(
            np.abs(np.asarray(got, dtype=float) - np.asarray(want, dtype=float)) <= tol
        )
    )


def _lab():
    sys.path.insert(0, os.getcwd())
    module = importlib.import_module(MODULE)
    return importlib.reload(module)  # pick up your latest edits


def _exact_budworm(r, k):
    """Exact positive equilibria from the cubic, split by stability (reference, not for students)."""
    roots = np.roots([-r / k, r, -(1 + r / k), r])
    roots = np.sort(roots[np.abs(roots.imag) < 1e-9].real)
    roots = roots[roots > 0]
    slope = r * (1 - 2 * roots / k) - 2 * roots / (1 + roots**2) ** 2
    return roots[slope < 0], roots[slope > 0]


# ---------------------------------------------------------------------------
# One function per step
# ---------------------------------------------------------------------------


def step0():
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        import scipy

        import streamlit  # noqa: F401
    except ImportError as exc:
        raise CheckFailed(
            f"A package is missing ({exc}). Install the course packages: see SETUP.md"
        ) from None

    fig, ax = plt.subplots()
    ax.plot([0, 1], [0, 1])
    plt.close(fig)
    return f"      numpy {np.__version__}, scipy {scipy.__version__}, matplotlib {matplotlib.__version__}, streamlit ok"


def step1():
    lab = _lab()
    f2 = lab.spruce_budworm(0.0, 2.0, 0.5, 10.0)
    f1 = lab.spruce_budworm(0.0, 1.0, 0.5, 10.0)
    expect(
        abs(f2) < 1e-12,
        f"f(2) at r=0.5, k=10 gave {f2}, expected 0 (x = 2 is the unstable equilibrium).",
    )
    expect(
        abs(f1 - (-0.05)) < 1e-12,
        f"f(1) at r=0.5, k=10 gave {f1}, expected -0.05 (growth 0.45 minus predation 0.5).",
    )
    x = np.array([0.5, 2.0, 7.0])
    out = lab.spruce_budworm(0.0, x, 0.5, 10.0)
    expect(
        np.shape(out) == (3,),
        "It must work on arrays: use NumPy operations, not math.* or if-statements.",
    )
    expect(
        abs(lab.spruce_budworm(0.0, 0.0, 0.5, 10.0)) < 1e-12,
        "f(0) must be 0: x = 0 is always an equilibrium.",
    )
    return "      f(1) = -0.05, f(2) = 0: as predicted"


def step2():
    lab = _lab()
    for r, k in [(0.5, 10.0), (0.4, 10.0), (0.3, 10.0), (0.6, 10.0), (0.5, 15.0)]:
        want_s, want_u = _exact_budworm(r, k)
        got_s, got_u = lab.find_equilibria(r, k)
        got_s, got_u = np.sort(np.atleast_1d(got_s)), np.sort(np.atleast_1d(got_u))
        expect(
            len(got_s) == len(want_s) and len(got_u) == len(want_u),
            f"r={r}, k={k}: found {len(got_s)} stable and {len(got_u)} unstable, expected {len(want_s)} and {len(want_u)}. "
            "Stable = f goes from positive to negative.",
        )
        expect(
            close(got_s, want_s, 2e-3) and close(got_u, want_u, 2e-3),
            f"r={r}, k={k}: stable {np.round(got_s, 3)} / unstable {np.round(got_u, 3)}, expected {np.round(want_s, 3)} / {np.round(want_u, 3)}. Did you interpolate?",
        )
    s, u = lab.find_equilibria(0.5, 10.0)
    return f"      r=0.5, k=10: stable {np.round(s, 3)}, unstable {np.round(u, 3)}"


def step3():
    lab = _lab()
    t0, x0 = np.array([0.0]), np.array([1.0])
    t, x = lab.evolve(t0, x0, 0.5, 10.0, duration=10.0, n_points=50)
    expect(
        len(t) == 51 and len(x) == 51,
        f"Expected 51 points (1 old + 50 new), got {len(t)} and {len(x)}.",
    )
    expect(
        t[0] == 0 and abs(t[-1] - 10) < 1e-9,
        f"Time should run from 0 to 10, got {t[0]} to {t[-1]}.",
    )
    expect(
        bool(np.all(np.diff(t) > 0)),
        "Time must be strictly increasing: do not repeat the starting point.",
    )
    expect(x[0] == 1.0, "The old values must stay at the front of the arrays.")
    t, x = lab.evolve(t, x, 0.5, 10.0, duration=90.0)
    expect(
        abs(x[-1] - 0.68338) < 1e-3,
        f"From x0 = 1 the population should settle at 0.6834, got {x[-1]:.4f}.",
    )
    t, x = lab.evolve(np.array([0.0]), np.array([8.0]), 0.5, 10.0, duration=100.0)
    expect(
        abs(x[-1] - 7.31662) < 1e-3,
        f"From x0 = 8 the population should settle at 7.3166, got {x[-1]:.4f}.",
    )
    # Hysteresis in r: the state decides the outcome, not only the parameters
    t, x = lab.evolve(np.array([0.0]), np.array([1.0]), 0.6, 10.0, duration=200.0)
    expect(
        abs(x[-1] - 7.9316) < 0.01,
        f"At r = 0.6 the refuge is gone: expected an outbreak near 7.93, got {x[-1]:.3f}.",
    )
    t, x = lab.evolve(t, x, 0.5, 10.0, duration=200.0)
    expect(
        abs(x[-1] - 7.3166) < 0.01,
        f"Back at r = 0.5 the population should STAY high (7.32), got {x[-1]:.3f}. Do you continue from x[-1]?",
    )
    return "      x0=1 -> 0.6834, x0=8 -> 7.3166, and the outbreak at r=0.6 does not reverse at r=0.5"


def step4():
    lab = _lab()
    f = lab.spruce_budworm
    t, y = lab.euler(f, 1.0, 10.0, 0.5, args=(0.5, 10.0))
    expect(
        np.shape(t) == (21,) and np.shape(y) == (1, 21),
        f"Expected shapes (21,) and (1, 21), got {np.shape(t)} and {np.shape(y)}.",
    )
    # By hand: f(1) = -0.05, so y1 = 1 + 0.5 * (-0.05) = 0.975
    expect(
        close(y[0, :2], [1.0, 0.975], 1e-9),
        f"First two values are {np.round(y[0, :2], 5)}, expected [1, 0.975] (y1 = y0 + h * f(y0) with f(1) = -0.05).",
    )
    ref = lab_reference(f, 1.0, 10.0, 0.5, 10.0)
    expect(
        abs(y[0, -1] - ref) < 0.02,
        f"x(10) = {y[0, -1]:.4f}, solve_ivp gives {ref:.4f}. Euler with h = 0.5 should be within about 0.01.",
    )
    t2, y2 = lab.euler(lambda t, y: np.array([-y[1], y[0]]), [1.0, 0.0], 1.0, 0.5)
    expect(
        np.shape(y2) == (2, 3),
        "Euler must also work for two variables: output shape should be (2, 3).",
    )
    return f"      Euler x(10) = {y[0, -1]:.5f}, solve_ivp {ref:.5f}"


def lab_reference(f, x0, t_end, r, k):
    from scipy.integrate import solve_ivp

    return solve_ivp(
        f, (0, t_end), [x0], args=(r, k), method="DOP853", rtol=1e-12, atol=1e-14
    ).y[0, -1]


def step5():
    lab = _lab()
    expect(
        close(lab.observed_order(4e-3, 1e-3), 2.0, 1e-9),
        f"observed_order(4e-3, 1e-3) gave {lab.observed_order(4e-3, 1e-3)}, expected 2.0 (the error fell by a factor 4 = 2^2).",
    )
    expect(
        close(lab.observed_order(1.0, 1.0), 0.0, 1e-9),
        "observed_order(1, 1) should be 0 (no improvement).",
    )
    _, _, orders_e = lab.convergence_study(lab.euler)
    _, _, orders_r = lab.convergence_study(lab.rk4)
    expect(
        abs(orders_e[-1] - 1) < 0.15,
        f"Measured Euler order {orders_e[-1]:.2f}, expected about 1. Check euler (Step 4) and observed_order.",
    )
    expect(
        abs(orders_r[-1] - 4) < 0.3,
        f"Measured RK4 order {orders_r[-1]:.2f}, expected about 4.",
    )
    return f"      measured order: Euler {orders_e[-1]:.2f}, RK4 {orders_r[-1]:.2f}"


def step6():
    lab = _lab()
    up = np.arange(5.0, 15.0 + 1e-9, 0.1)
    down = up[::-1]
    xs = np.asarray(lab.sweep_k(0.56, np.concatenate([up, down]), 1.0))
    expect(
        len(xs) == 2 * len(up),
        f"Expected one value per k ({2 * len(up)}), got {len(xs)}.",
    )
    xu, xd = xs[: len(up)], xs[len(up) :]
    k_up = up[np.argmax(np.diff(xu)) + 1]
    k_down = down[np.argmin(np.diff(xd)) + 1]
    expect(
        abs(k_up - 10.0) < 0.4,
        f"The upward jump is at k = {k_up:.1f}, expected near 10. Carry the state from one k to the next.",
    )
    expect(
        abs(k_down - 6.4) < 0.4,
        f"The downward jump is at k = {k_down:.1f}, expected near 6.4.",
    )
    return f"      jump up at k = {k_up:.1f}, jump down at k = {k_down:.1f}: hysteresis"


STEPS = {
    0: ("Setup: packages and a test plot", step0),
    1: ("A. The budworm model in code", step1),
    2: ("A. Find the equilibria", step2),
    3: ("B. Evolve with solve_ivp", step3),
    4: ("C. Euler's method", step4),
    5: ("C. Measure the order of a method", step5),
    6: ("Stretch: hysteresis sweep", step6),
}
STRETCH = 6


def check(step: int | None = None) -> bool:
    """Run one step (or all of them in order). Returns True if everything run passed."""
    steps = [step] if step is not None else [s for s in STEPS if s != STRETCH]
    done = 0
    for s in steps:
        title, fn = STEPS[s]
        label = f"Step {s}: {title}"
        try:
            detail = fn()
        except NotImplementedError as exc:
            print(
                f"[ TODO ] {label}\n      Not written yet ({exc}). Replace the `raise NotImplementedError` line."
            )
            break
        except CheckFailed as exc:
            print(f"[ FAIL ] {label}\n      {exc}")
        except Exception as exc:  # the student's code crashed
            tb = traceback.extract_tb(exc.__traceback__)
            where = next(
                (
                    f"line {f.lineno} of {os.path.basename(f.filename)}"
                    for f in reversed(tb)
                    if os.path.basename(f.filename) == f"{MODULE}.py"
                ),
                "your code",
            )
            print(
                f"[ FAIL ] {label}\n      Your code raised {type(exc).__name__}: {exc} (at {where})."
            )
        else:
            print(f"[ PASS ] {label}")
            if detail:
                print(detail)
            done += 1
    if step is None:
        total = len(steps)
        print(f"\nProgress: {'#' * done}{'.' * (total - done)}  {done}/{total} steps")
        if done == total:
            print("All steps pass. Run:  uv run streamlit run app.py")
        return done == total
    return done == 1


if __name__ == "__main__":
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    ok = check(int(args[0]) if args else None)
    sys.exit(0 if ok else 1)
