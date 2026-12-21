"""Session 3, part C: the three core budworm tasks and their checkpoints (pages 8-11, about 50 minutes)."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent))
import numpy as np  # noqa: E402
from scipy.integrate import solve_ivp  # noqa: E402
from s03_common import *  # noqa: E402,F403

XA = 4 - np.sqrt(11)


def f(x, r=0.5, k=10.0):
    return r * x * (1 - x / k) - x ** 2 / (1 + x ** 2)


class S03Budworm(Lecture):
    first_page = 8

    def build(self):
        # ---------------------------------------------------------------- 8. divider
        k_ = txt("PART 2", 12, at=(0.55, 0.30), color=C_MOSS, weight=W_BOLD)
        t_ = para("THE BUDWORM\nIN **CODE**", 40, w=SW(0.4), color=C_INK, weight=W_LIGHT, bweight=W_BOLD,
                  bcolor=C_OCEAN, ls=0.9, at=(0.55, 0.36))
        s_ = txt("Three core tasks, three checkpoints.", 16, at=(0.55, 0.61), color=C_SLATE)
        self.new_page(False, k_, t_, s_, layout="divider", say="""
            Part two: the budworm in code. Three tasks, each with a checkpoint from last session.""")

        # ---------------------------------------------------------------- 9. task 1
        pred = checkpoint((0.143, 0.25, 0.42, 0.15), "PREDICT FIRST",
                          "r = 0.5, k = 10: how many equilibria? Which are stable?", C_EMBER, C_PEACH)
        code = code_block([
            "def spruce_budworm(t, x, r=0.5, k=10):",
            "    return r * x * (1 - x / k) - x**2 / (1 + x**2)",
            "",
            "x = np.linspace(0, 10, 1000)",
            "dxdt = spruce_budworm(0, x, 0.5, 10.0)",
            "roots = x[1:][np.diff(np.sign(dxdt)) != 0]",
        ], (0.143, 0.45), 0.50, pt=12)
        chk = checkpoint((0.68, 0.25, 0.26, 0.30), "CHECKPOINT 1",
                         "Grid crossings\n**0.691 · 2.002 · 7.317**\n\nExact roots\n**0.683 · 2 · 7.317**")
        why = txt("Agreement to within the grid spacing, 0.01. The grid also finds x = 0.", 12, at=(0.68, 0.58),
                  w=0.26, color=C_SLATE)
        page = txt("Page: Budworm: the Model in Code", 12, at=(0.143, 0.80), color=C_SLATE)
        self.new_page("Task 1: the model in **code**", pred, page, say="""
            Task one. Before writing any code, predict: with r equal to one half and k equal to ten, how many
            equilibria, and which are stable? You know the answer from last session.""")
        self.step(say="""
            Then write the right-hand side as a Python function, with the signature solve_ivp expects: time first,
            then the state, then the parameters. Evaluate it on a fine grid and find where it changes sign.""")
        self.reveal(code)
        self.step(say="""
            Checkpoint one. The sign changes on the grid should be at about point six nine, two, and seven point
            three. The exact roots are four minus root eleven, two, and four plus root eleven. If you get anything
            else, there is a bug: stop and find it.""")
        self.reveal(chk, why)

        # ---------------------------------------------------------------- 10. task 2
        sol = solve_ivp(lambda t, y: f(y), (0, 40), [1.0], t_eval=np.linspace(0, 40, 400), rtol=1e-11, atol=1e-13)
        g = axes((0.17, 0.25, 0.39, 0.48), [0, 40, 10], [0, 10, 2], x_label="time", y_label="ln |x – 0.683|",
                 numbers=False)
        ax = g.ax
        ax.x_axis.add_numbers([10, 20, 30, 40], color=C_SLATE, font_size=22)
        for v in (-8, -4, 0):
            ax.add(MathTex(str(v), font_size=22, color=C_SLATE).next_to(ax.c2p(0, v + 10), LEFT, buff=0.12))
        logd = np.log(np.abs(sol.y[0] - XA))
        curve = VMobject(stroke_color=C_ELECTRIC, stroke_width=5).set_points_smoothly(
            [ax.c2p(t, y + 10) for t, y in zip(sol.t, logd) if y > -10])
        slope = (logd[300] - logd[200]) / (sol.t[300] - sol.t[200])
        ref = DashedLine(ax.c2p(5, logd[50] + 10), ax.c2p(40, logd[50] + 10 - 0.203 * 35), color=C_EMBER, stroke_width=3,
                         dash_length=0.1)
        ref_t = T("slope –0.203", 12, C_EMBER, W_MED).next_to(ax.c2p(22, logd[50] + 10 - 0.203 * 17), UR, buff=0.12)
        chk = checkpoint((0.62, 0.25, 0.32, 0.25), "CHECKPOINT 2",
                         f"From x₀ = 1:  x(50) = **0.683**\nMeasured decay rate **{slope:.3f}**\nPredicted f′(0.683) = **–0.203**")
        exp_ = checkpoint((0.62, 0.53, 0.32, 0.25), "EXPERIMENTS",
                          "x₀ = 1 against x₀ = 8: two different ends.\nx₀ = 2.01 to 2.5: about **27** time units. Why so slow?",
                          C_OCEAN, C_ICE)
        page = txt("Page: Budworm: Integration and Time Series", 12, at=(0.143, 0.80), color=C_SLATE)
        self.new_page("Task 2: **time series**", g, page, say="""
            Task two: integrate the model with solve_ivp, starting at x equals one, and plot the time series.""")
        self.step(say="""
            A sharper test than looking at the plot: take the logarithm of the distance to the refuge. Near a
            stable fixed point it decays like e to the f prime times t, so this should be a straight line, with
            slope f prime at the refuge.""")
        self.play(Create(curve), run_time=1.6); self.live += [curve]
        self.play(Create(ref), FadeIn(ref_t), run_time=0.8); self.live += [ref, ref_t]
        self.step(say="""
            Checkpoint two. x at time fifty is point six eight three, and the measured slope is minus point two zero
            three, exactly the derivative we computed by hand. The line bends at the far end only because we reach
            the solver's tolerance.""")
        self.reveal(chk)
        self.step(say="""
            Then two experiments. Start at one and at eight, and see the two different ends: bistability. And start
            at two point zero one, just above the threshold. It takes about twenty-seven time units to reach two and
            a half. Explain why with the slope at the threshold.""")
        self.reveal(exp_)

        # ---------------------------------------------------------------- 11. task 3
        app = panel((0.143, 0.25, 0.40, 0.44), fill=WHITE, stroke=C_SLATE, lw=1.2)
        side = rrect(0.143, 0.25, 0.12, 0.44, fill=C_SILVER, stroke=None, adj=0.05)
        sl = []
        for j, (name, frac) in enumerate((("r", 0.45), ("k", 0.85))):
            fy = 0.31 + 0.09 * j
            sl += [txt(f"**{name}**", 12, at=(0.155, fy - 0.03)), line_f((0.155, fy + 0.012), (0.25, fy + 0.012), C_SLATE, 2),
                   Dot([X(0.155 + frac * 0.095), Y(fy + 0.012), 0], radius=0.07, color=C_OCEAN)]
        btn = VGroup(rrect(0.155, 0.52, 0.095, 0.05, fill=C_OCEAN, stroke=None, adj=0.3),
                     box_label("**Evolve**", (0.155, 0.52, 0.095, 0.05), 11, color=WHITE))
        ax_ = axes((0.30, 0.30, 0.21, 0.30), [0, 3, 1], [0, 8, 4], numbers=False).ax
        tr = ax_.plot(lambda t: 0.68 + 0.32 * np.exp(-2 * t) if t < 1 else (0.68 + 7.2 * (1 - np.exp(-4 * (t - 1))) if t < 2 else 7.88 - 0.56 * (1 - np.exp(-4 * (t - 2)))),
                      x_range=[0, 3, 0.01], color=C_ELECTRIC, stroke_width=4)
        mock = VGroup(app, side, *sl, btn, ax_, tr)
        state = txt("Streamlit reruns the **whole script** on every click: keep t and x in **st.session_state**.", 13,
                    at=(0.143, 0.73), w=0.40, bcolor=C_OCEAN)
        pred = checkpoint((0.58, 0.25, 0.36, 0.22), "PREDICT FIRST",
                          "Start r = 0.5, k = 10. Evolve.\nRaise r to 0.6. Evolve.\nBack to r = 0.5. Evolve.", C_EMBER, C_PEACH)
        chk = checkpoint((0.58, 0.50, 0.36, 0.22), "CHECKPOINT 3",
                         "Refuge **0.68**, then outbreak **7.9**. Back at r = 0.5 it stays high, at **7.32**: it does not come back.")
        nxt = txt("This is **hysteresis**: session 4.", 13, at=(0.58, 0.75), bcolor=C_MOSS)
        self.new_page("Task 3: an **app**", mock, say="""
            Task three: a small Streamlit app. Sliders for r and k, and a button, Evolve, that continues the
            simulation from where it stopped.""")
        self.step(say="""
            The one idea you need: Streamlit runs your whole script again every time someone touches a widget. So
            the time and population arrays must live in st dot session state, or they are lost on every click.""")
        self.reveal(state)
        self.step(say="""
            And a prediction before you play. Start at r equals one half and evolve. Raise r to point six and
            evolve. Then put r back to one half and evolve again. Where does the population end?""")
        self.reveal(pred)
        self.step(say="""
            Checkpoint three. The refuge, then an outbreak near seven point nine, and when r goes back the
            population stays high, at seven point three two. Same parameters as at the start, different state.
            That is hysteresis, and it is next session's topic.""")
        self.reveal(chk, nxt)
