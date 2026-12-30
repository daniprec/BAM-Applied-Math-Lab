"""Tests for the Session 3 lab: the budworm model, solve_ivp, and your own solvers.

Run them with:   uv run pytest

How to read this file (it is a good habit for every project):
* One test checks one thing, and its name says what.
* The message after the comma in `assert condition, "message"` tells you what went wrong.
* The tests cover the corners that the dashboard cannot show: arrays, x = 0, extreme parameters,
  shapes, negative populations.
* The dashboard shows you whether it LOOKS right. The tests tell you whether it IS right.

Each test carries `@pytest.mark.step(n)`, so the dashboard can show one badge per step.
"""

import numpy as np
import pytest

from dashboard import reference as ref
from labs import lab03


# --------------------------------------------------------------------------------------
# Step 1. The model
# --------------------------------------------------------------------------------------
@pytest.mark.step(1)
def test_budworm_known_values():
    assert abs(lab03.spruce_budworm(0.0, 2.0, 0.5, 10.0)) < 1e-12, "f(2) at r=0.5, k=10 must be 0 (the unstable equilibrium)"
    got = lab03.spruce_budworm(0.0, 1.0, 0.5, 10.0)
    assert abs(got - (-0.05)) < 1e-12, f"f(1) at r=0.5, k=10 is -0.05 (growth 0.45 minus predation 0.5), got {got}"


@pytest.mark.step(1)
def test_budworm_zero_is_always_an_equilibrium():
    for r, k in [(0.1, 1.0), (0.5, 10.0), (1.0, 20.0)]:
        assert lab03.spruce_budworm(0.0, 0.0, r, k) == 0, f"f(0) must be 0 for r={r}, k={k}"


@pytest.mark.step(1)
def test_budworm_works_on_arrays():
    x = np.array([0.5, 2.0, 7.0])
    out = lab03.spruce_budworm(0.0, x, 0.5, 10.0)
    assert np.shape(out) == (3,), "Use NumPy operations (no math.*, no if): the output must have the shape of x"
    assert np.allclose(out, ref.rate(x, 0.5, 10.0)), "The array result disagrees with the model equation"


@pytest.mark.step(1)
def test_budworm_does_not_depend_on_time():
    assert lab03.spruce_budworm(0.0, 3.0, 0.5, 10.0) == lab03.spruce_budworm(99.0, 3.0, 0.5, 10.0), "t is not used by the model"


# --------------------------------------------------------------------------------------
# Step 2. Equilibria
# --------------------------------------------------------------------------------------
CASES = [(0.5, 10.0), (0.4, 10.0), (0.3, 10.0), (0.6, 10.0), (0.5, 15.0), (0.45, 12.0), (1.0, 20.0), (0.1, 1.0)]


@pytest.mark.step(2)
@pytest.mark.parametrize("r, k", CASES)
def test_equilibria_match_exact_cubic(r, k):
    want_s, want_u = ref.equilibria(r, k)
    got_s, got_u = lab03.find_equilibria(r, k)
    got_s, got_u = np.sort(np.atleast_1d(got_s)), np.sort(np.atleast_1d(got_u))
    assert len(got_s) == len(want_s) and len(got_u) == len(want_u), (
        f"r={r}, k={k}: found {len(got_s)} stable and {len(got_u)} unstable, expected {len(want_s)} and {len(want_u)}. "
        "Stable means f goes from positive to negative"
    )
    assert np.allclose(got_s, want_s, atol=2e-3) and np.allclose(got_u, want_u, atol=2e-3), (
        f"r={r}, k={k}: stable {np.round(got_s, 3)} / unstable {np.round(got_u, 3)}, expected {np.round(want_s, 3)} / {np.round(want_u, 3)}. Did you interpolate?"
    )


@pytest.mark.step(2)
def test_equilibria_empty_case_returns_arrays():
    stable, unstable = lab03.find_equilibria(0.1, 1.0)
    assert len(np.atleast_1d(unstable)) == 0, "r=0.1, k=1 has no unstable equilibrium: return an empty array, not None"


# --------------------------------------------------------------------------------------
# Step 3. evolve with solve_ivp
# --------------------------------------------------------------------------------------
@pytest.mark.step(3)
def test_evolve_sizes_and_time():
    t, x = lab03.evolve(np.array([0.0]), np.array([1.0]), 0.5, 10.0, duration=10.0, n_points=50)
    assert len(t) == 51 and len(x) == 51, f"Expected 51 points (1 old + 50 new), got {len(t)} and {len(x)}"
    assert t[0] == 0 and abs(t[-1] - 10) < 1e-9, f"Time must run from 0 to 10, got {t[0]} to {t[-1]}"
    assert np.all(np.diff(t) > 0), "Time must be strictly increasing: do not repeat the starting point"
    assert x[0] == 1.0, "The old values stay at the front of the arrays"


@pytest.mark.step(3)
@pytest.mark.parametrize("x0, want", [(1.0, 0.68338), (1.9, 0.68338), (2.1, 7.31662), (8.0, 7.31662)])
def test_evolve_reaches_the_right_equilibrium(x0, want):
    t, x = lab03.evolve(np.array([0.0]), np.array([x0]), 0.5, 10.0, duration=300.0)
    assert abs(x[-1] - want) < 2e-3, f"From x0={x0} the population should settle at {want}, got {x[-1]:.4f}"


@pytest.mark.step(3)
def test_evolve_continues_from_the_last_point():
    t, x = lab03.evolve(np.array([0.0]), np.array([1.0]), 0.6, 10.0, duration=200.0)
    assert abs(x[-1] - 7.9316) < 0.01, f"At r=0.6 the refuge is gone: expected an outbreak near 7.93, got {x[-1]:.3f}"
    t, x = lab03.evolve(t, x, 0.5, 10.0, duration=200.0)
    assert abs(x[-1] - 7.3166) < 0.01, f"Back at r=0.5 the outbreak must stay (7.32), got {x[-1]:.3f}. Do you continue from x[-1]?"
    assert abs(t[-1] - 400.0) < 1e-6, "The second call must extend time, not restart it"


@pytest.mark.step(3)
def test_evolve_never_returns_negative_populations(monkeypatch):
    # A fake model that pushes the population below zero: the result must still be clipped at 0.
    monkeypatch.setattr(lab03, "spruce_budworm", lambda t, x, r=0.5, k=10.0: -1e-3 * np.ones_like(x))
    t, x = lab03.evolve(np.array([0.0]), np.array([1e-3]), 0.5, 10.0, duration=10.0)
    assert np.all(x >= 0), "Populations are never negative: clip the result with np.clip(x, 0, None)"


@pytest.mark.step(3)
def test_evolve_passes_the_method_to_solve_ivp():
    with pytest.raises(ValueError):
        lab03.evolve(np.array([0.0]), np.array([1.0]), 0.5, 10.0, duration=5.0, method="not-a-method")


@pytest.mark.step(3)
@pytest.mark.parametrize("method", ["RK45", "DOP853", "Radau", "LSODA"])
def test_evolve_accepts_every_method(method):
    t, x = lab03.evolve(np.array([0.0]), np.array([8.0]), 0.5, 10.0, duration=100.0, method=method)
    assert abs(x[-1] - 7.31662) < 2e-3, f"method={method!r} gave {x[-1]:.4f}: pass method=method to solve_ivp"


# --------------------------------------------------------------------------------------
# Step 4. Euler
# --------------------------------------------------------------------------------------
@pytest.mark.step(4)
def test_euler_shapes_and_first_step():
    t, y = lab03.euler(lab03.spruce_budworm, 1.0, 10.0, 0.5, args=(0.5, 10.0))
    assert np.shape(t) == (21,) and np.shape(y) == (1, 21), f"Expected shapes (21,) and (1, 21), got {np.shape(t)} and {np.shape(y)}"
    assert abs(y[0, 1] - 0.975) < 1e-9, f"y1 = y0 + h*f(y0) = 1 + 0.5*(-0.05) = 0.975, got {y[0, 1]}"


@pytest.mark.step(4)
def test_euler_follows_solve_ivp_for_a_small_step():
    t, y = lab03.euler(lab03.spruce_budworm, 1.0, 10.0, 0.05, args=(0.5, 10.0))
    want = ref.solve(1.0, 0.5, 10.0, 10.0, 2)[1][-1]
    assert abs(y[0, -1] - want) < 0.01, f"x(10) = {y[0, -1]:.4f}, the reference gives {want:.4f}"


@pytest.mark.step(4)
def test_euler_keeps_an_equilibrium_fixed():
    t, y = lab03.euler(lab03.spruce_budworm, 2.0, 20.0, 1.0, args=(0.5, 10.0))
    assert np.allclose(y[0], 2.0, atol=1e-9), "Starting exactly at an equilibrium, x must not move"


@pytest.mark.step(4)
def test_euler_handles_two_variables():
    t, y = lab03.euler(lambda t, y: np.array([-y[1], y[0]]), [1.0, 0.0], 1.0, 0.5)
    assert np.shape(y) == (2, 3), "Euler must work for systems: the output shape is (n_variables, n_steps + 1)"


# --------------------------------------------------------------------------------------
# Step 5. Order of a method
# --------------------------------------------------------------------------------------
@pytest.mark.step(5)
def test_observed_order_formula():
    assert abs(lab03.observed_order(4e-3, 1e-3) - 2.0) < 1e-9, "The error fell by a factor 4 = 2^2, so the order is 2"
    assert abs(lab03.observed_order(1.0, 1.0)) < 1e-9, "No improvement means order 0"


@pytest.mark.step(5)
def test_orders_measured_on_the_budworm():
    _, _, orders_euler = lab03.convergence_study(lab03.euler)
    _, _, orders_rk4 = lab03.convergence_study(lab03.rk4)
    assert abs(orders_euler[-1] - 1) < 0.15, f"Measured Euler order {orders_euler[-1]:.2f}, expected about 1"
    assert abs(orders_rk4[-1] - 4) < 0.3, f"Measured RK4 order {orders_rk4[-1]:.2f}, expected about 4"


# --------------------------------------------------------------------------------------
# Step 6 (stretch). Hysteresis
# --------------------------------------------------------------------------------------
@pytest.mark.step(6)
def test_sweep_shows_hysteresis():
    up = np.arange(5.0, 15.0 + 1e-9, 0.1)
    down = up[::-1]
    xs = np.asarray(lab03.sweep_k(0.56, np.concatenate([up, down]), 1.0))
    assert len(xs) == 2 * len(up), f"Expected one value per k ({2 * len(up)}), got {len(xs)}"
    xu, xd = xs[: len(up)], xs[len(up):]
    k_up = up[np.argmax(np.diff(xu)) + 1]
    k_down = down[np.argmin(np.diff(xd)) + 1]
    assert abs(k_up - 10.0) < 0.4, f"The upward jump is at k = {k_up:.1f}, expected near 10. Carry the state from one k to the next"
    assert abs(k_down - 6.4) < 0.4, f"The downward jump is at k = {k_down:.1f}, expected near 6.4"
