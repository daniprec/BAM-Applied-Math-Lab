"""PROVIDED dashboard for the Session 3 lab. You do not need to edit this file.

Run it from this folder:

    uv run streamlit run app.py

It imports YOUR functions from lab03.py. A tab unlocks when the steps it needs are
done. If your code is correct, the pictures are correct: that is the test.
"""

from __future__ import annotations

import importlib
import os

import numpy as np
import streamlit as st

import checks
import viz

st.set_page_config(page_title="Session 3 lab: 1D ODEs", layout="wide")

MODULE = os.environ.get("LAB_MODULE", "lab03")
lab = importlib.reload(importlib.import_module(MODULE))  # pick up edits to your file


class Locked(Exception):
    """A step the tab needs is not written yet."""


def call(step, fn, *args, **kwargs):
    """Call one of your functions. Turn 'not written yet' into a friendly message."""
    try:
        return fn(*args, **kwargs)
    except NotImplementedError:
        raise Locked(step) from None


def locked_message(step):
    st.info(f"This tab unlocks when Step {step} is written. In a terminal: `uv run python checks.py {step}`")


def equilibria(r, k):
    """Your find_equilibria if it is written, else empty arrays (the tab still works)."""
    try:
        s, u = lab.find_equilibria(r, k)
        return np.atleast_1d(s), np.atleast_1d(u)
    except NotImplementedError:
        return np.array([]), np.array([])


# ---------------------------------------------------------------------------
# Sidebar: progress from the same checks you run in the terminal
# ---------------------------------------------------------------------------
st.sidebar.header("Your progress")
for s in range(1, checks.STRETCH):
    title, fn = checks.STEPS[s]
    try:
        fn()
        st.sidebar.markdown(f"**Step {s}** passed. {title}")
    except NotImplementedError:
        st.sidebar.markdown(f"Step {s}: not written yet. {title}")
    except Exception:
        st.sidebar.markdown(f"Step {s}: does not pass yet. {title}")
st.sidebar.caption("Same checks as `uv run python checks.py`. Edit lab03.py, save, then press R in the app.")

st.title("Session 3 laboratory: numerical tools for one-dimensional models")
tab_model, tab_play, tab_solver, tab_hyst = st.tabs(
    ["A. The model (steps 1-2)", "B. Solve and play (step 3)", "C. Your own solvers (steps 4-5)", "Hysteresis (stretch)"]
)

# ---------------------------------------------------------------------------
# Tab A: the model, before any solver runs
# ---------------------------------------------------------------------------
with tab_model:
    st.latex(r"\frac{dx}{dt} = r\,x\left(1-\frac{x}{k}\right) - \frac{x^2}{1+x^2}")
    st.markdown(
        "Before solving anything, read the model from its rate plot: where the curve is positive "
        "the population grows, where it is negative it shrinks. Move `r` and `k` and say what happens to the equilibria."
    )
    c1, c2 = st.columns(2)
    r_a = c1.slider("growth rate r", 0.1, 1.0, 0.5, 0.01, key="r_a")
    k_a = c2.slider("carrying capacity k", 1.0, 20.0, 10.0, 0.1, key="k_a")
    try:
        xg = np.linspace(0, k_a, 800)
        fg = np.asarray(call(1, lab.spruce_budworm, 0.0, xg, r_a, k_a))
        s_a, u_a = equilibria(r_a, k_a)
        st.pyplot(viz.plot_rate(xg, fg, None, s_a, u_a))
        if len(s_a) + len(u_a) == 0:
            st.caption("Equilibria are marked once Step 2 is written.")
        else:
            st.markdown(
                f"Stable: **{', '.join(f'{v:.3f}' for v in s_a) or 'none'}**. "
                f"Unstable: **{', '.join(f'{v:.3f}' for v in u_a) or 'none'}**."
            )
    except Locked as e:
        locked_message(e.args[0])

# ---------------------------------------------------------------------------
# Tab B: solve and play
# ---------------------------------------------------------------------------
with tab_play:
    st.markdown("Use `solve_ivp` (through your `evolve`) to follow the population in time.")
    c1, c2, c3, c4 = st.columns(4)
    r = c1.slider("growth rate r", 0.1, 1.0, 0.5, 0.01)
    k = c2.slider("carrying capacity k", 1.0, 20.0, 10.0, 0.1)
    x_start = c3.slider("initial population x0 (applies on Reset)", 0.1, 12.0, 1.0, 0.1)
    duration = c4.slider("time to evolve", 5, 100, 20, 5)
    if "t" not in st.session_state:
        st.session_state.t, st.session_state.x = np.array([0.0]), np.array([x_start])
    b1, b2, _ = st.columns([1, 1, 6])
    evolve_clicked = b1.button("Evolve", type="primary")
    if b2.button("Reset"):
        st.session_state.t, st.session_state.x = np.array([0.0]), np.array([x_start])
    try:
        if evolve_clicked:
            st.session_state.t, st.session_state.x = call(3, lab.evolve, st.session_state.t, st.session_state.x, r, k, duration=float(duration))
        t, x = st.session_state.t, st.session_state.x
        xg = np.linspace(0, k, 800)
        fg = np.asarray(call(1, lab.spruce_budworm, 0.0, xg, r, k))
        stable, unstable = equilibria(r, k)
        left, right = st.columns(2)
        left.pyplot(viz.plot_rate(xg, fg, x[-1], stable, unstable))
        right.pyplot(viz.plot_series(t, x, stable, unstable))
        st.markdown(f"Current population: **{x[-1]:.3f}** at time {t[-1]:.0f}.")
        st.caption("Try: r = 0.5, evolve; raise r to 0.6, evolve; lower r back to 0.5, evolve. Where does the population stay?")
    except Locked as e:
        locked_message(e.args[0])

# ---------------------------------------------------------------------------
# Tab C: your own solvers against solve_ivp
# ---------------------------------------------------------------------------
with tab_solver:
    st.markdown(
        "Your `euler`, the provided `rk4` and `solve_ivp` (grey) on the same budworm problem. "
        "Increase the step until Euler goes wrong. Near the refuge `f'(x)` is about -0.2, so Euler is stable only for h below roughly 10."
    )
    c1, c2, c3, c4 = st.columns(4)
    r_c = c1.slider("growth rate r", 0.1, 1.0, 0.5, 0.01, key="r_c")
    k_c = c2.slider("carrying capacity k", 1.0, 20.0, 10.0, 0.1, key="k_c")
    x_c = c3.slider("initial population x0", 0.1, 12.0, 1.0, 0.1, key="x_c")
    h = c4.select_slider("step size h", options=[0.05, 0.1, 0.25, 0.5, 1.0, 2.0, 4.0, 8.0, 12.0, 15.0], value=1.0)
    t_end = 60.0
    try:
        t_e, y_e = call(4, lab.euler, lab.spruce_budworm, x_c, t_end, h, args=(r_c, k_c))
        t_r, y_r = lab.rk4(lab.spruce_budworm, x_c, t_end, h, args=(r_c, k_c))
        t_ref, x_ref = call(3, lab.evolve, np.array([0.0]), np.array([x_c]), r_c, k_c, duration=t_end, n_points=400)
        left, right = st.columns(2)
        left.pyplot(viz.plot_solvers(t_ref, x_ref, t_e, y_e[0], t_r, y_r[0], h))
        steps, e_euler, o_euler = call(5, lab.convergence_study, lab.euler, r=r_c, k=k_c)
        _, e_rk4, o_rk4 = lab.convergence_study(lab.rk4, r=r_c, k=k_c)
        right.pyplot(viz.plot_convergence(steps, e_euler, e_rk4))
        st.markdown(f"Measured order of Euler: **{o_euler[-1]:.2f}**. Measured order of RK4: **{o_rk4[-1]:.2f}**.")
    except Locked as e:
        locked_message(e.args[0])

# ---------------------------------------------------------------------------
# Tab: hysteresis (stretch)
# ---------------------------------------------------------------------------
with tab_hyst:
    st.markdown("Raise k slowly, then lower it, carrying the population over from one k to the next.")
    c1, c2, c3 = st.columns(3)
    r_h = c1.slider("growth rate r ", 0.45, 0.6, 0.56, 0.01)
    k_lo, k_hi = c2.slider("range of k", 3.0, 20.0, (5.0, 15.0), 0.5)
    dk = c3.select_slider("step in k", options=[0.05, 0.1, 0.25, 0.5], value=0.1)
    if st.button("Run the sweep", type="primary"):
        try:
            ks = np.arange(k_lo, k_hi + 1e-9, dk)
            with st.spinner("Integrating..."):
                xs = np.asarray(call(6, lab.sweep_k, r_h, np.concatenate([ks, ks[::-1]]), 1.0))
            st.pyplot(viz.plot_hysteresis(ks, xs[: len(ks)], ks[::-1], xs[len(ks):], r_h))
        except Locked as e:
            locked_message(e.args[0])
