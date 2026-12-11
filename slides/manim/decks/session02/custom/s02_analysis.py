"""Session 2, part C: fixed points, stability and bistability (pages 13-20, about 30 minutes)."""
import numpy as np
from scipy.integrate import solve_ivp
from course.lecture import *

R0, K0 = 0.5, 10.0                       # worked example used throughout
XA, XB, XC = 4 - np.sqrt(11), 2.0, 4 + np.sqrt(11)


def f(x, r=R0, k=K0):
    return r * x * (1 - x / k) - x ** 2 / (1 + x ** 2)


def hump(x):
    return x / (1 + x ** 2)


def card(box, head, body, fg, bg, pt=14):
    c_ = panel(box, fill=bg)
    if head.startswith("$"):                      # maths heading: Montserrat has no <, >, Greek
        h_ = tex(head.strip("$"), size=34, color=fg)
        h_.move_to([X(box[0] + 0.02), Y(box[1] + 0.045), 0], aligned_edge=LEFT)
    else:
        h_ = txt(f"**{head}**", 15, at=(box[0] + 0.02, box[1] + 0.025), color=fg)
    b_ = txt(body, pt, at=(box[0] + 0.02, box[1] + 0.085), w=box[2] - 0.04, ls=1.1)
    return VGroup(c_, h_, b_)


def phase_arrow(ax, a, b, color, y=0.0):
    return Arrow(ax.c2p(a, y), ax.c2p(b, y), buff=0, color=color, stroke_width=5, tip_length=0.18,
                 max_tip_length_to_length_ratio=0.5)


class S02Analysis(Lecture):
    first_page = 13

    def build(self):
        # ---------------------------------------------------------------- 13. divider
        k_ = txt("PART 2", 12, at=(0.55, 0.30), color=C_MOSS, weight=W_BOLD)
        t_ = para("WHERE CAN\nIT **REST?**", 40, w=SW(0.4), color=C_INK, weight=W_LIGHT, bweight=W_BOLD, bcolor=C_OCEAN,
                  ls=0.9, at=(0.55, 0.36))
        s_ = txt("Fixed points, stability, bistability.", 16, at=(0.55, 0.61), color=C_SLATE)
        self.new_page(False, k_, t_, s_, layout="divider", say="""
            Part two. Where can the budworm population rest, and will it stay there? We answer both questions
            without solving the equation.""")

        # ---------------------------------------------------------------- 14. line against hump
        eq = tex(r"r\Big(1-\frac{x}{k}\Big)", "=", r"\frac{x}{1+x^2}", size=60).move_to([X(0.33), Y(0.40), 0])
        pre = txt("Fixed points: **x = 0**, or divide f(x) = 0 by x:", 14, at=(0.143, 0.24), w=0.40, bcolor=C_OCEAN)
        g = axes((0.60, 0.22, 0.33, 0.50), [0, 10, 2], [0, 0.7, 0.5], x_label="x", numbers=False)
        ax = g.ax
        ax.x_axis.add_numbers([2, 4, 6, 8, 10], color=C_SLATE, font_size=22)
        curve = ax.plot(hump, x_range=[0, 10, 0.02], color=C_INK, stroke_width=5)
        lines = {r: ax.plot(lambda x, r=r: r * (1 - x / K0), x_range=[0, 10, 0.05], color=c, stroke_width=4)
                 for r, c in [(0.3, C_MOSS), (0.5, C_ELECTRIC), (0.65, C_EMBER)]}
        lab = {r: T(f"r = {r}", 12, c, W_BOLD).next_to(ax.c2p(0, r), LEFT, buff=0.12)
               for r, c in [(0.3, C_MOSS), (0.5, C_ELECTRIC), (0.65, C_EMBER)]}
        dots = [Dot(ax.c2p(x, hump(x)), radius=0.075, color=C_ELECTRIC) for x in (XA, XB, XC)]
        names = [T(n, 13, C_ELECTRIC, W_BOLD).next_to(d, s, buff=0.08) for n, d, s in zip("abc", dots, (DR, UR, UP))]
        rot = txt("Changing **r** rotates the line about (k, 0).\nChanging **k** moves its foot.", 13, at=(0.143, 0.66),
                  w=0.40, color=C_SLATE, bcolor=C_INK, ls=1.1)
        cnt = panel((0.143, 0.78, 0.80, 0.08), fill=C_ICE)
        cnt_t = box_label("One, two or **three** intersections: count them by eye.", (0.143, 0.78, 0.80, 0.08), 14,
                          weight=W_NORMAL, bweight=W_BOLD, bcolor=C_OCEAN)
        self.new_page("Line against **hump**", pre, eq, g, say="""
            x equals zero is always a fixed point. For the others, divide by x. Per capita growth must equal per
            capita predation.""")
        self.step(say="""
            On the left, a straight line: it carries both parameters. It crosses the vertical axis at r and the
            horizontal axis at k.""")
        self.highlight(eq, 0, 0, "a line: all\nthe parameters", side=DOWN, label_w=0.16)
        self.step(say="""
            On the right, a fixed hump: it rises to one half at x equals one and then decays. No parameters at all.
            That was the reward for our choice of scales.""")
        self.highlight(eq, 2, 2, "a fixed hump:\nno parameters", side=DOWN, label_w=0.16)
        self.play(Create(curve), run_time=1.0); self.live += [curve]
        self.step(say="""
            Fixed points are intersections. Take k equal to ten. A low line, r equals point three, crosses the
            hump once, on its rising side. A steep line, r equals point six five, crosses once, on the decaying
            side. In between, at r equals one half, there are three crossings. We call them a, b and c.""")
        for r in (0.3, 0.65, 0.5):
            self.play(Create(lines[r]), FadeIn(lab[r]), run_time=0.8); self.live += [lines[r], lab[r]]
        self.play(*[FadeIn(d) for d in dots], *[FadeIn(n) for n in names], run_time=0.6); self.live += dots + names
        self.reveal(rot, VGroup(cnt, cnt_t))

        # ---------------------------------------------------------------- 15. one or three
        cub = tex("P(x)", "=", r"-\frac{r}{k}x^3", r"+\,r x^2", r"-\Big(1+\frac{r}{k}\Big)x", r"+\,r", "=0", size=56)
        cub.move_to([X(0.53), Y(0.36), 0])
        how = txt("Multiply by k(1 + x²):", 14, at=(0.143, 0.24), color=C_SLATE)
        desc = txt("Signs **–  +  –  +**: three changes.  **Descartes:** 1 or 3 positive roots, never 0 or 2 (except at "
                   "a double root).", 14, at=(0.143, 0.58), w=0.80, bcolor=C_OCEAN)
        box_ = panel((0.143, 0.70, 0.80, 0.13), fill=C_PALE)
        box_t = box_label("Three need **k above 3√3** (about 5.2).  For k = 10: **r from 0.384 to 0.560**.",
                          (0.143, 0.70, 0.80, 0.13), 15, weight=W_NORMAL, bweight=W_BOLD, bcolor=C_MOSS)
        self.new_page("One or **three**", how, cub, say="""
            The picture can be made exact. Multiply the fixed point equation by k times one plus x squared, and
            you get a cubic.""")
        self.step(say="""
            Look only at the signs of the coefficients: minus, plus, minus, plus. Three sign changes.""")
        for i, s_ in zip((2, 3, 4, 5), ("–", "+", "–", "+")):
            self.highlight(cub, i, 2 if s_ == "–" else 1, f"**{s_}**", side=DOWN, label_w=0.04, pt=16, rt=0.5)
        self.step(say="""
            Descartes' rule of signs then says that the number of positive roots is three or one. Never zero, and
            never two, except at the special values of r where two roots merge.""")
        self.reveal(desc)
        self.step(say="""
            Strogatz shows that three fixed points are possible only when k is larger than three root three, about
            five point two. For k equal to ten, you need r between about point three eight four and point five six.
            We compute these boundaries in session four.""")
        self.reveal(VGroup(box_, box_t))

        # ---------------------------------------------------------------- 16. linear stability
        eq = tex(r"\dot\eta", "=", r"f'(x^*)", r"\,\eta", r"\quad\Rightarrow\quad", r"\eta(t)\approx\eta(0)\,e^{f'(x^*)\,t}",
                 size=56).move_to([X(0.53), Y(0.33), 0])
        pre = txt("Perturb a fixed point slightly and Taylor-expand f.", 14, at=(0.143, 0.22), color=C_SLATE)
        c1 = card((0.143, 0.52, 0.255, 0.20), "$f'(x^*)<0$", "**stable**\ndecays at rate |f′(x*)|", C_MOSS, C_PALE)
        c2 = card((0.415, 0.52, 0.255, 0.20), "$f'(x^*)>0$", "**unstable**\nperturbations grow", C_EMBER, C_PEACH)
        c3 = card((0.687, 0.52, 0.255, 0.20), "$f'(x^*)=0$", "**test fails**\ne.g. f(x) = x³", C_SLATE, C_SILVER)
        zero = txt("At x = 0 the slope is **f′(0) = r, positive**.  Growth beats predation when budworms are rare, so x = 0 is unstable.",
                   13, at=(0.143, 0.78), w=0.80, bcolor=C_OCEAN)
        self.new_page("Linear **stability**", pre, eq, say="""
            Now stability. Push the population a little away from a fixed point: x equals x star plus eta. Expand
            f to first order. The perturbation obeys a linear equation, and grows or decays exponentially.""")
        self.step(say="Everything depends on one number: the slope of f at the fixed point.")
        self.highlight(eq, 2, 0, "slope of f\nat the fixed point", side=DOWN, label_w=0.18)
        self.step(say="""
            Negative slope: the perturbation decays, and one over the absolute slope is the time it takes. Positive
            slope: it grows. Zero slope: the test says nothing, as x cubed and minus x cubed show.""")
        self.reveal(c1, c2, c3, lag=0.3, rt=1.2)
        self.step(say="""
            At zero, the slope is r, which is positive. A handful of budworms always grows, because predation
            vanishes like x squared while growth vanishes like x. That is the type three switch at work.""")
        self.reveal(zero)

        # ---------------------------------------------------------------- 17. worked example
        g = axes((0.16, 0.27, 0.40, 0.48), [0, 8.5, 2], [-0.4, 0.4, 0.2], x_label="x", y_label="rate f(x)", numbers=False)
        ax = g.ax
        ax.x_axis.add_numbers([2, 4, 6, 8], color=C_SLATE, font_size=22)
        rate = ax.plot(f, x_range=[0, 8.5, 0.02], color=C_INK, stroke_width=5)
        arr = [phase_arrow(ax, 2.6, 6.3, C_ELECTRIC), phase_arrow(ax, 1.75, 0.95, C_ELECTRIC),
               phase_arrow(ax, 8.4, 7.6, C_ELECTRIC)]
        fp = [Dot(ax.c2p(x, 0), radius=0.09, color=C_MOSS) for x in (XA, XC)]
        fp += [Circle(radius=0.09, color=C_EMBER, stroke_width=4, fill_color=WHITE, fill_opacity=1).move_to(ax.c2p(x, 0))
               for x in (0.0, XB)]
        cols = (0.60, 0.68, 0.77, 0.885)
        head = [txt(h, 13, at=(c, 0.29), color=C_SLATE, weight=W_BOLD) for h, c in zip(("x*", "f′(x*)", "type", "1/|f′|"), cols)]
        rows_ = [("0", "+0.50", "unstable", "2.0", C_EMBER), ("0.68", "−0.20", "refuge", "4.9", C_MOSS),
                 ("2", "+0.14", "threshold", "7.1", C_EMBER), ("7.32", "−0.24", "outbreak", "4.2", C_MOSS)]
        table = []
        for j, (a, b, c, d, col) in enumerate(rows_):
            fy = 0.36 + 0.075 * j
            table.append(VGroup(*[txt(v, 14, at=(cx, fy), color=col if i == 2 else C_INK, weight=W_MED if i == 2 else W_NORMAL)
                                  for i, (v, cx) in enumerate(zip((a, b, c, d), cols))]))
        rule = line_f((0.60, 0.335), (0.94, 0.335), C_SLATE, 1.0)
        exact = txt("Exact values: 4 – √11, 2 and 4 + √11 (exercise 1 on the website).", 12, at=(0.60, 0.67), w=0.34, color=C_SLATE)
        alt = panel((0.143, 0.78, 0.80, 0.08), fill=C_ICE)
        alt_t = box_label("Stable and unstable **alternate**.  Relaxation: about 3 years (A/B = 0.65 yr).",
                          (0.143, 0.78, 0.80, 0.08), 14, weight=W_NORMAL, bweight=W_BOLD, bcolor=C_OCEAN)
        self.new_page("A worked **example**", g, say="""
            Let's do the worked example: r equals one half, k equals ten. Here is the rate, dx over d tau, against
            x.""")
        self.play(Create(rate), run_time=1.4); self.live += [rate]
        self.step(say="""
            Where the rate is positive, x moves right; where it is negative, x moves left. The arrows on the axis
            are the phase line. Filled dots attract, hollow dots repel.""")
        self.play(*[GrowArrow(a) for a in arr], *[FadeIn(d) for d in fp], run_time=1.0); self.live += arr + fp
        self.step(say="""
            The same answer from the slopes. Zero is unstable. The refuge at point six eight has slope minus point
            two: stable. The middle point, exactly two, has slope plus point one four: unstable, it is the
            threshold. The outbreak at seven point three two has slope minus point two four: stable.""")
        self.reveal(rule, *head, *table, lag=0.15, rt=1.4)
        self.reveal(exact)
        self.step(say="""
            Notice that stable and unstable alternate along the line. That is always true for simple fixed points
            in one dimension, because the sign of f must flip at each one. And the characteristic times are about
            five units. With the time unit of point six five years, the budworm settles in about three years,
            fast compared with the forest, as we assumed.""")
        self.reveal(VGroup(alt, alt_t))

        # ---------------------------------------------------------------- 18. divider
        k_ = txt("PART 3", 12, at=(0.55, 0.30), color=C_MOSS, weight=W_BOLD)
        t_ = para("TWO\n**FUTURES**", 40, w=SW(0.4), color=C_INK, weight=W_LIGHT, bweight=W_BOLD, bcolor=C_OCEAN,
                  ls=0.9, at=(0.55, 0.36))
        s_ = txt("Same forest, two populations.", 16, at=(0.55, 0.61), color=C_SLATE)
        self.new_page(False, k_, t_, s_, layout="divider", say="""
            Part three. Two stable fixed points for the same forest. What does that mean in practice?""")

        # ---------------------------------------------------------------- 19. bistability
        g = axes((0.16, 0.27, 0.44, 0.50), [0, 60, 10], [0, 10, 2], x_label="time", y_label="x", numbers=False)
        ax = g.ax
        ax.x_axis.add_numbers([0, 20, 40, 60], color=C_SLATE, font_size=22)
        ax.y_axis.add_numbers([2, 4, 6, 8, 10], color=C_SLATE, font_size=22)
        thr = DashedLine(ax.c2p(0, XB), ax.c2p(60, XB), color=C_SLATE, stroke_width=3, dash_length=0.1)
        thr_t = T("threshold x = 2", 12, C_SLATE, W_MED).next_to(ax.c2p(60, XB), UP, buff=0.08).shift(LEFT * 0.9)
        trajs = []
        for x0 in (0.2, 1.0, 1.9, 2.1, 4.0, 9.5):
            sol = solve_ivp(lambda t, y: f(y), (0, 60), [x0], t_eval=np.linspace(0, 60, 400), rtol=1e-8)
            pts = [ax.c2p(t, y) for t, y in zip(sol.t, sol.y[0])]
            trajs.append(VMobject(stroke_color=C_ELECTRIC if x0 < XB else C_EMBER, stroke_width=4).set_points_smoothly(pts))
        b1 = card((0.65, 0.27, 0.29, 0.15), "$0<x_0<2$", "ends at **refuge**, 0.68", C_ELECTRIC, C_ICE)
        b2 = card((0.65, 0.44, 0.29, 0.15), "$x_0>2$", "ends at **outbreak**, 7.32", C_EMBER, C_PEACH)
        mono = txt("Basins are **intervals**. Solutions are **monotone**: no overshoot, no oscillation.", 13,
                   at=(0.65, 0.63), w=0.29, bcolor=C_OCEAN)
        slow = txt("Starts near 2 wait a long time: f′(2) = 0.14 is small.", 12, at=(0.65, 0.78), w=0.29, color=C_SLATE)
        self.new_page("**Bistability**", g, thr, thr_t, say="""
            Here are six trajectories for r equals one half and k equals ten, computed numerically. The dashed
            line is the threshold, x equals two.""")
        self.play(LaggedStart(*[Create(m) for m in trajs], lag_ratio=0.15), run_time=2.4); self.live += trajs
        self.step(say="""
            Everything that starts below two ends at the refuge. Everything above two ends at the outbreak. The
            system is bistable: the long-run state depends on where you start. Each set of starting points is a
            basin of attraction, and in one dimension basins are intervals.""")
        self.reveal(b1, b2, lag=0.3)
        self.step(say="""
            Two more things. Solutions are monotone, they never overshoot. And the trajectories that start close to
            two take a long time to leave it, because the slope there, point one four, is small.""")
        self.reveal(mono, slow)

        # ---------------------------------------------------------------- 20. two ways to an outbreak
        ga = axes((0.16, 0.34, 0.33, 0.14), [0, 9, 1], [-1, 1, 1], numbers=False)
        axa = ga.ax
        axa.y_axis.set_opacity(0)
        pts = [Dot(axa.c2p(x, 0), radius=0.085, color=C_MOSS) for x in (XA, XC)]
        pts.append(Circle(radius=0.085, color=C_EMBER, stroke_width=4, fill_color=WHITE, fill_opacity=1).move_to(axa.c2p(XB, 0)))
        kick = CurvedArrow(axa.c2p(XA, 0.15), axa.c2p(2.8, 0.15), angle=-1.6, color=C_EMBER, stroke_width=5, tip_length=0.18)
        kick_t = T("kick", 12, C_EMBER, W_BOLD).next_to(kick, UP, buff=0.05)
        ta = txt("**1. A kick.** Immigration or a good year pushes x past the threshold. **r** and **k** do not change.",
                 13, at=(0.143, 0.62), w=0.36, bcolor=C_EMBER)
        gb = axes((0.60, 0.25, 0.32, 0.32), [0, 10, 2], [0, 0.7, 0.5], numbers=False)
        axb = gb.ax
        hb = axb.plot(hump, x_range=[0, 10, 0.02], color=C_INK, stroke_width=4)
        drift = [axb.plot(lambda x, r=r: r * (1 - x / K0), x_range=[0, 10, 0.05], color=c, stroke_width=3)
                 for r, c in [(0.40, C_SILVER), (0.48, C_SLATE), (0.56, C_ELECTRIC)]]
        tb = txt("**2. A slow drift.** The forest grows, **r** rises, the line steepens: refuge and threshold "
                 "**collide** and vanish.", 13, at=(0.60, 0.62), w=0.33, bcolor=C_ELECTRIC)
        hyst = panel((0.143, 0.80, 0.80, 0.08), fill=C_PALE)
        hyst_t = box_label("Lowering r again does **not** end the outbreak.  Saddle-node and hysteresis: session 4.",
                           (0.143, 0.80, 0.80, 0.08), 14, weight=W_NORMAL, bweight=W_BOLD, bcolor=C_MOSS)
        self.new_page("Two ways to an **outbreak**", ga, *pts, gb, hb, say="""
            The budworm sits at the refuge. How can an outbreak start? There are two ways.""")
        self.step(say="""
            The first is a kick. Moths fly in from a neighbouring stand, or a warm year boosts survival, and the
            density jumps past the threshold. Nothing about the forest has changed, yet the population runs off to
            the outbreak level.""")
        self.play(Create(kick), FadeIn(kick_t), run_time=0.9); self.live += [kick, kick_t]
        self.reveal(ta)
        self.step(say="""
            The second is a slow drift. As the forest grows, r increases and the line gets steeper. The refuge and
            the threshold move towards each other, and at r about point five six they collide and disappear. The
            population has nowhere to go but up.""")
        self.play(LaggedStart(*[Create(m) for m in drift], lag_ratio=0.5), run_time=2.0); self.live += drift
        self.reveal(tb)
        self.step(say="""
            And here is the unpleasant part. Once the outbreak has started, bringing r back down a little does not
            end it, because the outbreak state still exists there. This is a saddle-node bifurcation, with
            hysteresis. Both are the subject of session four.""")
        self.reveal(VGroup(hyst, hyst_t))
