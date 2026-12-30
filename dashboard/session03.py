"""Lab page for Session 3: numerical tools for one-dimensional models. PROVIDED."""

from __future__ import annotations

import numpy as np
import streamlit as st

from dashboard import plots, reference as ref
from dashboard.status import Status, load_lab
from dashboard.steps import SESSIONS
from dashboard.ui import number_challenge, panel, predict, strip

S = 3
SOLVERS = ["solve_ivp RK45", "solve_ivp DOP853", "solve_ivp Radau", "solve_ivp LSODA", "Your Euler (Step 4)", "RK4 (provided)"]
H_OPTIONS = [0.1, 0.25, 0.5, 1.0, 2.0, 4.0, 8.0, 12.0]


def render() -> None:
    cfg = SESSIONS[S]
    status = Status(S)
    lab, load_error = load_lab(S)
    st.title(f"Session {S}: {cfg['title']}")
    st.caption(cfg["subtitle"] + ". Your code is in `labs/lab03.py`. Edit it, save, and this page updates.")
    if load_error:
        st.error(f"`labs/lab03.py` cannot be loaded: {load_error}. Fix it and save.", icon=":material/error:")
        lab = None
    elif status.error:
        st.error(f"The tests cannot run: {status.error}", icon=":material/error:")
    strip(status, list(cfg["steps"]))
    tab_a, tab_b, tab_c, tab_s = st.tabs(["A. The model", "B. Solve and play", "C. Your own solvers", "Stretch: hysteresis"])
    if lab is None:
        return
    with tab_a:
        part_a(status, lab)
    with tab_b:
        part_b(status, lab)
    with tab_c:
        part_c(status, lab)
    with tab_s:
        part_s(status, lab)


def equilibria_or_none(lab, r, k):
    try:
        s, u = lab.find_equilibria(r, k)
        return np.atleast_1d(s), np.atleast_1d(u)
    except NotImplementedError:
        return None, None


# ----------------------------------------------------------------------------------------------
def part_a(status, lab):
    st.markdown(
        r"The model: $\dfrac{dx}{dt} = r\,x\left(1-\dfrac{x}{k}\right) - \dfrac{x^2}{1+x^2}$. "
        "Before any solver runs, read it from its rate plot: where the curve is above zero the population grows (blue arrows), "
        "where it is below it shrinks (red arrows)."
    )
    c1, c2, c3 = st.columns(3)
    r = c1.slider("growth rate r", 0.1, 1.0, 0.5, 0.01, key="a_r")
    k = c2.slider("carrying capacity k", 1.0, 20.0, 10.0, 0.1, key="a_k")
    x0 = c3.slider("starting population x0", 0.05, float(k), min(3.0, float(k)), 0.05, key="a_x0")
    left, right = st.columns([3, 2])
    with left:
        def draw():
            x = np.linspace(0, k, 800)
            f = np.asarray(lab.spruce_budworm(0.0, x, r, k), dtype=float)
            s, u = equilibria_or_none(lab, r, k)
            st.pyplot(plots.rate(x, f, x0, s, u))
            if s is None:
                st.caption("Complete Step 2 (Find the equilibria) to mark them on this plot.")
        panel(status, [1], "draw the rate plot of your model", draw)
    with right:
        def readout():
            s, u = lab.find_equilibria(r, k)
            s, u = np.atleast_1d(s), np.atleast_1d(u)
            st.metric("Positive equilibria", len(s) + len(u))
            st.markdown(f"Stable (filled): **{', '.join(f'{v:.3f}' for v in s) or 'none'}**")
            st.markdown(f"Unstable (open): **{', '.join(f'{v:.3f}' for v in u) or 'none'}**")
            st.caption("An unstable equilibrium is a threshold: start on one side of it and you go to the refuge, on the other and you go to the outbreak.")
        panel(status, [1, 2], "read the equilibria", readout)
    predict(
        "a_p1", "r = 0.5, k = 10, and you start at x0 = 3. Where will the population end up?",
        ["It dies out (0)", "It goes to the refuge (about 0.7)", "It stays at 3", "It goes to the outbreak (about 7.3)"],
        "It goes to the outbreak (about 7.3)",
        f"Above the threshold at 2 the rate is positive, so the population grows until it meets the stable equilibrium at {ref.end_state(3, 0.5, 10):.2f}.",
    )
    lo, hi = ref.r_bistable_range(10.0)
    number_challenge(
        "a_c1", "With k = 10, the refuge disappears when r grows past some value. Find it with the sliders (look for the moment only one equilibrium is left).",
        hi, 0.01, "Past this value only the outbreak remains. In session 4 you will see why this is a saddle-node bifurcation.",
    )
    number_challenge(
        "a_c2", "With r = 0.5, bistability needs a large enough forest. What is the smallest k with three equilibria?",
        ref.k_bistability_starts(0.5), 0.3, "For smaller k the outbreak equilibrium does not exist: the forest cannot feed it.", step=0.1,
    )


# ----------------------------------------------------------------------------------------------
def advance(lab, solver, t, x, r, k, duration, h):
    """Continue the simulation with the chosen solver."""
    if solver.startswith("solve_ivp"):
        method = solver.split()[1]
        return lab.evolve(t, x, r, k, duration=float(duration), method=method)
    fn = lab.euler if solver.startswith("Your Euler") else lab.rk4
    tt, y = fn(lab.spruce_budworm, float(x[-1]), float(duration), float(h), args=(r, k))
    return np.concatenate([t, t[-1] + tt[1:]]), np.concatenate([x, y[0, 1:]])


def needs_for(solver):
    if solver.startswith("solve_ivp"):
        return [1, 3]
    return [1, 4] if solver.startswith("Your Euler") else [1]


def part_b(status, lab):
    st.markdown("Now let a solver follow the population in time. Choose the solver, press **Evolve** several times, change `r` in between.")
    c1, c2, c3, c4 = st.columns(4)
    solver = c1.selectbox("Solver", SOLVERS, key="b_solver")
    h = c2.select_slider("Step h (Euler and RK4)", H_OPTIONS, value=0.5, key="b_h", disabled=solver.startswith("solve_ivp"))
    r = c3.slider("growth rate r", 0.1, 1.0, 0.5, 0.01, key="b_r")
    k = c4.slider("carrying capacity k", 1.0, 20.0, 10.0, 0.1, key="b_k")
    c5, c6, c7, _ = st.columns([2, 2, 1, 1])
    x_start = c5.slider("starting population x0 (used on Reset)", 0.05, 12.0, 1.0, 0.05, key="b_x0")
    duration = c6.slider("time to evolve", 5, 200, 40, 5, key="b_dur")
    if "b_t" not in st.session_state:
        st.session_state.b_t, st.session_state.b_x = np.array([0.0]), np.array([x_start])
    b1, b2, b3, _ = st.columns([1, 1, 1.3, 6])
    go = b1.button("Evolve", type="primary", key="b_go")
    if b2.button("Reset", key="b_reset"):
        st.session_state.b_t, st.session_state.b_x = np.array([0.0]), np.array([x_start])
    fan_go = b3.button("Fan of starts", key="b_fan")
    need = needs_for(solver)

    left, right = st.columns(2)
    with left:
        def draw_rate():
            t, x = st.session_state.b_t, st.session_state.b_x
            s, u = equilibria_or_none(lab, r, k)
            xg = np.linspace(0, k, 800)
            st.pyplot(plots.rate(xg, np.asarray(lab.spruce_budworm(0.0, xg, r, k), dtype=float), float(x[-1]), s, u))
        panel(status, [1], "draw the rate plot", draw_rate)
    with right:
        def draw():
            if go:
                st.session_state.b_t, st.session_state.b_x = advance(lab, solver, st.session_state.b_t, st.session_state.b_x, r, k, duration, h)
            t, x = st.session_state.b_t, st.session_state.b_x
            s, u = equilibria_or_none(lab, r, k)
            st.pyplot(plots.series(t, x, s, u, f"Time series with {solver.split(' (')[0]}"))
            st.markdown(f"Current population **{x[-1]:.3f}** at time {t[-1]:.0f}.")
        panel(status, need, f"run {solver.split(' (')[0]}", draw)
    st.caption("Try: r = 0.5, Evolve; raise r to 0.6, Evolve; lower r back to 0.5, Evolve. Where does the population stay?")

    with st.expander("A fan of starting populations (the explorer of session 2, with your code)"):
        def draw_fan():
            s, u = equilibria_or_none(lab, r, k)
            trajs = []
            for x0 in [0.2, 0.7, 1.5, 1.9, 2.05, 2.5, 4.0, 6.0, 9.0]:
                if x0 <= max(k, 10):
                    t, x = lab.evolve(np.array([0.0]), np.array([x0]), r, k, duration=120.0)
                    trajs.append((t, x))
            st.pyplot(plots.fan(trajs, s, u))
            st.caption("Drag r towards 0.6 and press again: the refuge and the threshold meet and the blue trajectories all go to the outbreak.")
        if fan_go or st.session_state.get("b_fan_shown"):
            st.session_state.b_fan_shown = True
            panel(status, [1, 3], "draw the fan", draw_fan)
        else:
            st.caption("Press **Fan of starts** above.")

    with st.expander("The outbreak game: raise r, then lower it back"):
        game(status, lab)


GAME = [(0.5, "Phase 1: r = 0.5. The forest is young. Start at x0 = 1."), (0.6, "Phase 2: r = 0.6. The forest matures."), (0.5, "Phase 3: r back to 0.5. The forest is as before.")]


def game(status, lab):
    st.markdown("Predict each phase, then run it with your own `evolve`. At the end, the score is how often your prediction matched.")
    if "g_phase" not in st.session_state:
        st.session_state.g_phase, st.session_state.g_t, st.session_state.g_x, st.session_state.g_hits = 0, np.array([0.0]), np.array([1.0]), []
    phase = st.session_state.g_phase
    if phase < 3:
        r, text = GAME[phase]
        st.markdown(f"**{text}**")
        guess = st.radio("Where is the population at the end of this phase?", ["In the refuge (below 2)", "In the outbreak (above 2)"], index=None, key=f"g_guess_{phase}")
        if st.button("Run this phase", key=f"g_run_{phase}", disabled=guess is None):
            def draw():
                t, x = lab.evolve(st.session_state.g_t, st.session_state.g_x, r, 10.0, duration=150.0)
                outbreak = bool(x[-1] > 2)
                st.session_state.g_hits.append((guess.startswith("In the outbreak")) == outbreak)
                st.session_state.g_t, st.session_state.g_x, st.session_state.g_phase = t, x, phase + 1
            if panel(status, [1, 3], "run the game", draw):
                st.rerun()
    else:
        t, x = st.session_state.g_t, st.session_state.g_x
        bands = [(150.0 * i, 150.0 * (i + 1), f"r = {GAME[i][0]}") for i in range(3)]
        st.pyplot(plots.series(t, x, None, [2.0], "Outbreak game", bands))
        hits = sum(st.session_state.g_hits)
        st.success(f"Score: {hits} out of 3. The outbreak that started at r = 0.6 did not go away when r came back to 0.5: that is hysteresis, the subject of session 4.")
    if st.button("Play again", key="g_again"):
        for key in ("g_phase", "g_t", "g_x", "g_hits"):
            st.session_state.pop(key, None)
        st.rerun()


# ----------------------------------------------------------------------------------------------
def part_c(status, lab):
    st.markdown(
        "You trusted `solve_ivp`. Is it right, and what does it cost? Compare it with Euler (yours) and RK4 (provided) on the same problem. "
        "The grey curve is a reference computed with a very tight tolerance."
    )
    c1, c2, c3, c4, c5 = st.columns(5)
    r = c1.slider("growth rate r", 0.1, 1.0, 0.5, 0.01, key="c_r")
    k = c2.slider("carrying capacity k", 1.0, 20.0, 10.0, 0.1, key="c_k")
    x0 = c3.slider("starting x0", 0.05, 12.0, 2.1, 0.05, key="c_x0")
    t_end = c4.select_slider("final time", [10, 20, 40, 60], value=40, key="c_T")
    h = c5.select_slider("step h", H_OPTIONS, value=1.0, key="c_h")
    t_end = float(t_end)

    def draw():
        rt, rx = ref.solve(x0, r, k, t_end, 600)
        curves, rows = [], []
        tr, yr = lab.rk4(lab.spruce_budworm, x0, t_end, h, args=(r, k))
        curves.append(("RK4 (provided)", tr, yr[0], plots.OCEAN, "s"))
        rows.append(("RK4 (provided)", f"{len(tr) - 1}", 4 * (len(tr) - 1), abs(yr[0, -1] - rx[-1])))
        try:
            te, ye = lab.euler(lab.spruce_budworm, x0, t_end, h, args=(r, k))
            curves.append(("Your Euler", te, ye[0], plots.RED, "o"))
            rows.append(("Your Euler", f"{len(te) - 1}", len(te) - 1, abs(ye[0, -1] - rx[-1])))
        except NotImplementedError:
            st.info("Complete Step 4 (Euler's method) to add your Euler to this plot.", icon=":material/lock:")
        from scipy.integrate import solve_ivp
        sol = solve_ivp(lab.spruce_budworm, (0, t_end), [x0], args=(r, k), rtol=1e-6, atol=1e-9)
        rows.append(("solve_ivp RK45", f"{len(sol.t) - 1}", sol.nfev, abs(sol.y[0, -1] - rx[-1])))
        left, right = st.columns([5, 4])
        left.pyplot(plots.solvers(rt, rx, curves, f"Same model, different solvers (h = {h:g})"))
        right.markdown("| Solver | Steps | f evals | Error |\n|---|---|---|---|\n" + "\n".join(f"| {n} | {s} | {e} | {err:.1e} |" for n, s, e, err in rows))
        right.caption("Accuracy has a price: compare the error with the number of f evaluations. RK45 takes adaptive steps.")
        st.caption("Near the refuge the slope of f is about -0.2, so Euler is only stable for h below about 10. Try h = 12: it oscillates and never settles.")
    panel(status, [1], "compare the solvers", draw)

    st.subheader("The order of a method")

    def draw_order():
        steps, e_euler, o_euler = lab.convergence_study(lab.euler, r=r, k=k, x0=x0, t_end=20.0)
        _, e_rk4, o_rk4 = lab.convergence_study(lab.rk4, r=r, k=k, x0=x0, t_end=20.0)
        left, right = st.columns([3, 2])
        left.pyplot(plots.convergence(steps, e_euler, e_rk4))
        right.metric("Measured order of Euler", f"{o_euler[-1]:.2f}")
        right.metric("Measured order of RK4", f"{o_rk4[-1]:.2f}")
        st.session_state["c_order"] = float(o_euler[-1])
    done = panel(status, [1, 4, 5], "measure the order of the methods", draw_order)
    predict(
        "c_p1", "You halve the step h of Euler. By what factor does its error fall?", ["2", "4", "16"], "2",
        "Euler is first order: error is proportional to h, so halving h halves the error. RK4, fourth order, divides it by 16."
        + (f" You measured an order of {st.session_state['c_order']:.2f}." if done and "c_order" in st.session_state else ""),
    )


# ----------------------------------------------------------------------------------------------
def part_s(status, lab):
    st.markdown("Raise k slowly, then lower it, carrying the population from one k to the next. Session 4 explains what you will see.")
    c1, c2, c3 = st.columns(3)
    r = c1.slider("growth rate r", 0.45, 0.6, 0.56, 0.01, key="s_r")
    k_lo, k_hi = c2.slider("range of k", 3.0, 20.0, (5.0, 15.0), 0.5, key="s_k")
    dk = c3.select_slider("step in k", [0.05, 0.1, 0.25, 0.5], value=0.1, key="s_dk")
    if st.button("Run the sweep", type="primary", key="s_go"):
        st.session_state["s_run"] = (r, k_lo, k_hi, dk)

    def draw():
        rr, lo, hi, d = st.session_state["s_run"]
        ks = np.arange(lo, hi + 1e-9, d)
        with st.spinner("Integrating..."):
            xs = np.asarray(lab.sweep_k(rr, np.concatenate([ks, ks[::-1]]), 1.0))
        st.pyplot(plots.hysteresis(ks, xs[: len(ks)], ks[::-1], xs[len(ks):], rr))
    if "s_run" in st.session_state or status.state(6) == "todo":
        panel(status, [1, 6], "run the sweep", draw if "s_run" in st.session_state else (lambda: None))
    else:
        st.caption("Press **Run the sweep**.")
