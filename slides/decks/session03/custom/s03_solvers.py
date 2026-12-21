"""Session 3, part B: Euler, order of accuracy, adaptive steps (pages 4-7, about 14 minutes)."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent))
import numpy as np  # noqa: E402
from s03_common import *  # noqa: E402,F403

LAM, Y0, TEND = 0.5, 2.0, 10.0          # test problem of the Solving IVPs page


def rhs(y):
    return -LAM * y


def euler(h, T=TEND):
    y = Y0
    for _ in range(int(round(T / h))):
        y = y + h * rhs(y)
    return y


def rk4(h, T=TEND):
    y = Y0
    for _ in range(int(round(T / h))):
        k1 = rhs(y); k2 = rhs(y + h / 2 * k1); k3 = rhs(y + h / 2 * k2); k4 = rhs(y + h * k3)
        y = y + h / 6 * (k1 + 2 * k2 + 2 * k3 + k4)
    return y


class S03Solvers(Lecture):
    first_page = 4

    def build(self):
        # ---------------------------------------------------------------- 4. divider
        k_ = txt("PART 1", 12, at=(0.55, 0.30), color=C_MOSS, weight=W_BOLD)
        t_ = para("SOLVERS YOU\nCAN **TRUST**", 40, w=SW(0.4), color=C_INK, weight=W_LIGHT, bweight=W_BOLD,
                  bcolor=C_OCEAN, ls=0.9, at=(0.55, 0.36))
        s_ = txt("Page: Solving Initial Value Problems.", 16, at=(0.55, 0.61), color=C_SLATE)
        self.new_page(False, k_, t_, s_, layout="divider", say="""
            Part one: what happens inside a numerical solver, in five minutes.""")

        # ---------------------------------------------------------------- 5. Euler
        eq = tex("y_{n+1}", "=", "y_n", "+", "h", r"\,f(t_n, y_n)", size=60).move_to([X(0.30), Y(0.34), 0])
        g = axes((0.60, 0.27, 0.32, 0.42), [0, 6, 1], [0, 2.2, 1], x_label="t", y_label="y", numbers=False)
        ax = g.ax
        ax.x_axis.add_numbers([2, 4, 6], color=C_SLATE, font_size=22)
        exact = ax.plot(lambda t: Y0 * np.exp(-LAM * t), x_range=[0, 6, 0.02], color=C_INK, stroke_width=4)
        ts = np.arange(0, 7, 1.0); ys = Y0 * (1 - LAM) ** ts
        poly = VMobject(stroke_color=C_EMBER, stroke_width=4).set_points_as_corners([ax.c2p(t, y) for t, y in zip(ts, ys)])
        dots = [Dot(ax.c2p(t, y), radius=0.06, color=C_EMBER) for t, y in zip(ts, ys)]
        leg = txt("**exact**  2e^(–t/2)\n**Euler**, h = 1", 12, at=(0.76, 0.30), w=0.17, color=C_SLATE, bcolor=C_INK, ls=1.1)
        idea = txt("Follow the tangent for a time **h**, then look again.", 14, at=(0.143, 0.58), w=0.40, bcolor=C_OCEAN)
        loc = txt("One step makes an error of order h². Over a fixed time, about 1/h steps: global error of order "
                  "**h**.", 13, at=(0.143, 0.68), w=0.40, color=C_SLATE, bcolor=C_INK)
        self.new_page("Euler's **method**", eq, g, exact, say="""
            The simplest solver is Euler's method. Our test problem is y dot equals minus one half y, starting at
            two, whose exact solution we know.""")
        self.step(say="Euler's rule: take the slope now, f of t n, y n...")
        self.highlight(eq, 5, 0, "slope now", side=DOWN, label_w=0.12)
        self.step(say="...and follow it for a time step h. Then look again and repeat.")
        self.highlight(eq, 4, 2, "step", side=DOWN, label_w=0.08)
        self.play(Create(poly), *[FadeIn(d) for d in dots], run_time=1.4); self.live += [poly, *dots]
        self.reveal(leg, idea)
        self.step(say="""
            Each step makes a small error, of order h squared, because we ignore the curvature. Over a fixed time
            we take about one over h steps, so the global error is of order h. Euler is a first-order method.""")
        self.reveal(loc)

        # ---------------------------------------------------------------- 6. order
        hs = [1.0, 0.5, 0.25, 0.125, 0.0625]
        ex = Y0 * np.exp(-LAM * TEND)
        e_eu = [abs(euler(h) - ex) for h in hs]
        e_rk = [abs(rk4(h) - ex) for h in hs]
        g = axes((0.17, 0.25, 0.39, 0.46), [0, 4, 1], [0, 10, 3], x_label="step h", y_label="error at t = 10",
                 numbers=False)
        ax = g.ax
        xl = [T(s_, 11, C_SLATE).next_to(ax.c2p(v, 0), DOWN, buff=0.15)
              for v, s_ in zip([0, 1, 2, 3, 4], ["1/16", "1/8", "1/4", "1/2", "1"])]
        yl = [MathTex(f"10^{{{v}}}", font_size=24, color=C_SLATE).next_to(ax.c2p(0, v + 11), LEFT, buff=0.12)
              for v in (-10, -7, -4, -1)]

        def loglog(errs, col):
            pts = [ax.c2p(np.log2(h) + 4, np.log10(e) + 11) for h, e in zip(hs, errs)]
            ln = VMobject(stroke_color=col, stroke_width=4).set_points_as_corners(pts)
            return VGroup(ln, *[Dot(p, radius=0.06, color=col) for p in pts])
        c_eu, c_rk = loglog(e_eu, C_EMBER), loglog(e_rk, C_ELECTRIC)
        l_eu = T("Euler", 13, C_EMBER, W_BOLD).next_to(c_eu[3], UP, buff=0.2)
        l_rk = T("RK4", 13, C_ELECTRIC, W_BOLD).next_to(c_rk[3], DOWN + RIGHT, buff=0.1)
        q = panel((0.62, 0.27, 0.32, 0.16), fill=C_PEACH)
        q_t = para("**Predict:** halve h. By what factor does the error fall, for Euler and for RK4?", 14, w=SW(0.29),
                   color=C_INK, bcolor=C_EMBER, box=(0.62, 0.27, 0.32, 0.16), valign="mid", inset=0.15)
        law = tex(r"\text{error}\approx C\,h^{p}", size=48).move_to([X(0.78), Y(0.51), 0])
        tab = txt(f"**Euler**  p = 1:  ratio **2**   (measured {e_eu[-2] / e_eu[-1]:.2f})\n"
                  f"**RK4**  p = 4:  ratio **16**   (measured {e_rk[-2] / e_rk[-1]:.1f})", 13, at=(0.62, 0.58), w=0.33, ls=1.3)
        slope = txt("On log–log axes the order is the **slope**.", 13, at=(0.62, 0.70), w=0.32, color=C_SLATE, bcolor=C_INK)
        self.new_page("Order of **accuracy**", g, *xl, *yl, q, q_t, say="""
            Before you run the convergence table on the page, a prediction. If you halve the step, by what factor
            does the error fall, for Euler and for the classical fourth-order Runge-Kutta method? Write it down.""")
        self.step(say="""
            Here is the answer, from the same code as the page. The error behaves like a constant times h to the
            power p, the order. Halving h divides the Euler error by two, and the Runge-Kutta error by sixteen.""")
        self.play(Create(c_eu), Create(c_rk), FadeIn(l_eu), FadeIn(l_rk), run_time=1.6)
        self.live += [c_eu, c_rk, l_eu, l_rk]
        self.reveal(law, tab)
        self.step(say="""
            On log-log axes the order is the slope of the line. This is how you check that a solver, or your own
            code, does what it claims.""")
        self.reveal(slope)

        # ---------------------------------------------------------------- 7. adaptive steps and solve_ivp
        tol = tex(r"|\text{local error}_i|", r"\;\le\;", r"\texttt{atol}", "+", r"\texttt{rtol}", r"\cdot|y_i|", size=48)
        tol.move_to([X(0.53), Y(0.29), 0])
        code = code_block([
            "sol = solve_ivp(spruce_budworm,          # f(t, y, *args)",
            "                (0, 50),                 # t_span",
            "                [1.0],                   # y0",
            "                args=(0.5, 10.0),        # r, k",
            "                t_eval=np.linspace(0, 50, 500),",
            "                rtol=1e-8, atol=1e-10)",
        ], (0.143, 0.47), 0.56, pt=12)
        rk45 = txt("Default **RK45** (Dormand–Prince): two formulas per step; their difference estimates the error "
                   "and sets the next h.", 13, at=(0.73, 0.47), w=0.21, bcolor=C_OCEAN)
        warn = panel((0.143, 0.80, 0.80, 0.08), fill=C_PEACH)
        warn_t = box_label("Tolerances bound the **local** error per step. Still **verify** the result.",
                           (0.143, 0.80, 0.80, 0.08), 14, weight=W_NORMAL, bweight=W_BOLD, bcolor=C_EMBER)
        self.new_page("Adaptive **steps**", tol, say="""
            In practice you will not choose h yourself. solve_ivp estimates the error of each step and accepts the
            step only if every component is below this tolerance.""")
        self.step(say="rtol is the relative part: it matters when y is large.")
        self.highlight(tol, 4, 0, "relative", side=DOWN, label_w=0.1)
        self.step(say="atol is the absolute part: it takes over when y is close to zero.")
        self.highlight(tol, 2, 2, "absolute", side=DOWN, label_w=0.1)
        self.step(say="""
            This is the call you will write today. The right-hand side has the signature t, y, then the parameters,
            which you pass with args. Note the tuple: args equals bracket point five comma ten. The default method,
            RK45, uses two formulas of different order in each step; their difference estimates the error and sets
            the next step.""")
        self.reveal(code, rk45)
        self.step(say="""
            One warning: the tolerances control the error of each step, not of the whole solution. So you still
            verify, against an exact solution or a number you know.""")
        self.reveal(VGroup(warn, warn_t))
