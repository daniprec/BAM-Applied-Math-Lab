"""Independent reference answers for the budworm model (not your code).

The tests compare your functions with these, and the dashboard uses them to reveal predictions.
"""

from __future__ import annotations

import numpy as np
from scipy.integrate import solve_ivp


def rate(x, r, k):
    return r * x * (1 - x / k) - x**2 / (1 + x**2)


def equilibria(r: float, k: float):
    """Exact positive equilibria from the cubic, split by stability: (stable, unstable)."""
    roots = np.roots([-r / k, r, -(1 + r / k), r])
    roots = np.sort(roots[np.abs(roots.imag) < 1e-9].real)
    roots = roots[roots > 0]
    slope = r * (1 - 2 * roots / k) - 2 * roots / (1 + roots**2) ** 2
    return roots[slope < 0], roots[slope > 0]


def solve(x0: float, r: float, k: float, t_end: float, n: int = 400):
    """Very accurate trajectory (DOP853, rtol 1e-12). Returns t, x."""
    t = np.linspace(0, t_end, n)
    sol = solve_ivp(lambda _t, y: rate(y, r, k), (0, t_end), [x0], t_eval=t, method="DOP853", rtol=1e-12, atol=1e-14)
    return sol.t, sol.y[0]


def end_state(x0: float, r: float, k: float, t_end: float = 400.0) -> float:
    return float(solve(x0, r, k, t_end, 2)[1][-1])


def r_bistable_range(k: float):
    """(r_low, r_high) between which there are three equilibria (to 1e-3): the outbreak appears at
    r_low and the refuge disappears at r_high."""
    rs = [r for r in np.arange(0.05, 1.0, 1e-3) if len(equilibria(r, k)[0]) == 2]
    return (float(min(rs)), float(max(rs))) if rs else (float("nan"), float("nan"))


def k_bistability_starts(r: float, lo: float = 1.0, hi: float = 20.0) -> float:
    """Smallest k (to 0.01) at which there are three equilibria: bistability starts."""
    for k in np.arange(lo, hi, 0.01):
        if len(equilibria(r, k)[0]) == 2:
            return float(k)
    return float("nan")
