"""Session 1, part B: what is a mathematical model? (pages 12-24, about 30 minutes)."""
from course.lecture import *


def logistic(t, r, k, n0=5.0):
    return k / (1 + (k / n0 - 1) * np.exp(-r * t))


def tint(m, color, buff=0.08):
    return SurroundingRectangle(m, buff=buff, corner_radius=0.08, stroke_width=0, fill_color=color, fill_opacity=1).set_z_index(-5)


class Model(Lecture):
    first_page = 12

    def build(self):
        # ---------------------------------------------------------------- 12. divider
        k = txt("PART 2", 11, at=(0.55, 0.30), color=C_MOSS, weight=W_BOLD)
        t = para("WHAT IS A\n**MODEL**?", 40, w=SW(0.4), color=C_INK, weight=W_LIGHT, bweight=W_BOLD, bcolor=C_OCEAN,
                 ls=0.9, at=(0.55, 0.36))
        s = txt("Simplify on purpose, then check.", 16, at=(0.55, 0.61), color=C_SLATE)
        self.new_page(False, k, t, s, layout="divider", say="""
            Now the main question of today. What is a mathematical model, and how do we know whether one is good?""")

        # ---------------------------------------------------------------- 13. a deliberate simplification
        words = ["Temperature", "Rainfall", "Tree age", "Birds", "Parasites", "Disease",
                 "Wind", "Soil", "Genes", "Food supply", "Population size", "Birth rate"]
        kept = {"Population size": ("population  N", 0), "Birth rate": ("growth rate  r", 1), "Food supply": ("capacity  K", 2)}
        cloud = {}
        for i, w_ in enumerate(words):
            fx, fy = 0.15 + (i % 3) * 0.135, 0.31 + (i // 3) * 0.1
            cloud[w_] = T(w_, 13, C_GREY, W_MED).move_to([X(fx + 0.06), Y(fy), 0])
        left_h = txt("**A real insect population**", 14, at=(0.143, 0.22), color=C_SLATE)
        right_box = panel((0.62, 0.24, 0.30, 0.42), fill=C_PALE)
        right_h = box_label("**THE MODEL KEEPS**", (0.62, 0.26, 0.30, 0.06), 13, color=C_MOSS)
        arrow = line_f((0.565, 0.45), (0.61, 0.45), C_GREEN, 3, arrow=True)
        msg = txt("Deciding what to keep is the hard part.", 16, at=(0.143, 0.76), color=C_OCEAN, weight=W_MED)
        self.new_page("A deliberate **simplification**", left_h, *cloud.values(), say="""
            A model is a deliberate simplification. Think of an insect population in a forest. Its size depends on
            temperature, rain, the age of the trees, birds, parasites, disease, and much more.""")
        self.step(say="""
            A model throws almost all of that away. Here we keep three things: the size of the population, how fast
            it grows, and how many insects the food supply can carry. Everything else is gone, on purpose.""")
        targets = []
        for w_, (lab, j) in kept.items():
            targets.append(T(lab, 15, C_INK, W_BOLD).move_to([X(0.77), Y(0.38 + j * 0.09), 0]))
        self.play(FadeIn(right_box), FadeIn(right_h), GrowArrow(arrow),
                  *[cloud[w_].animate.set_color(C_MOSS) for w_ in kept], run_time=0.6)
        self.play(*[TransformFromCopy(cloud[w_], tg) for w_, tg in zip(kept, targets)], run_time=1.0)
        self.live += [right_box, right_h, arrow, *targets]
        self.step(say="The art of modeling lies in deciding what to keep.")
        self.reveal(msg)

        # ---------------------------------------------------------------- 14. three ingredients
        eq = tex(r"\frac{dN}{dt}", "=", "r", "N", r"\Big(1-", r"\frac{N}{K}", r"\Big)", size=84).move_to([X(0.53), Y(0.40), 0])
        cards = []
        spec = [("STATE", "what we track in time", "N(t)", 0), ("PARAMETERS", "fixed during one experiment", "r, K", 1),
                ("RULE", "how the state changes", "the equation", 2)]
        for j, (head, line, sym, hl) in enumerate(spec):
            fx = 0.143 + j * 0.275
            fg, bg = HL[hl]
            c_ = panel((fx, 0.63, 0.25, 0.17), fill=bg)
            h_ = txt(f"**{head}**", 12, at=(fx + 0.02, 0.655), color=fg)
            s_ = txt(f"**{sym}**", 15, at=(fx + 0.02, 0.70), color=C_INK)
            l_ = txt(line, 11, at=(fx + 0.02, 0.75), color=C_INK, w=0.22)
            cards.append(VGroup(c_, h_, s_, l_))
        self.new_page("Three **ingredients**", eq, say="""
            Let's take apart the model we just built. It is the logistic equation: the rate of change of N
            equals r times N times one minus N over K. Every model in Part One has the same three ingredients.""")
        self.step(say="""
            First, the state: the quantity we follow in time. Here it is the population N.""")
        fg, bg = HL[0]
        nn = VGroup(eq[3], eq[5][0])
        self.play(FadeIn(tint(eq[3], bg)), FadeIn(tint(eq[5][0], bg)), FadeIn(tint(eq[0][1], bg)),
                  nn.animate.set_color(fg), eq[0][1].animate.set_color(fg), FadeIn(cards[0], shift=UP * 0.1), run_time=0.8)
        self.live += [cards[0]]
        self.step(say="""
            Second, the parameters: numbers that stay fixed during one experiment. The growth rate r, and the
            carrying capacity K.""")
        fg, bg = HL[1]
        self.play(FadeIn(tint(eq[2], bg)), FadeIn(tint(eq[5][2], bg)),
                  eq[2].animate.set_color(fg), eq[5][2].animate.set_color(fg), FadeIn(cards[1], shift=UP * 0.1), run_time=0.8)
        self.live += [cards[1]]
        self.step(say="""
            Third, the rule, which says how the state changes. In the first part of the course the rule is an
            ordinary differential equation. Later it will be random, spatial, on a network, or a discrete rule.""")
        fg, bg = HL[2]
        frame = SurroundingRectangle(eq, buff=0.3, corner_radius=0.15, stroke_color=fg, stroke_width=4)
        self.play(Create(frame), FadeIn(cards[2], shift=UP * 0.1), run_time=0.8)
        self.live += [frame, cards[2]]
        # keep the tints with the page: they are in the scene; collect them so the next page clears them
        self.live += [m for m in self.mobjects if isinstance(m, SurroundingRectangle) and m not in self.live]

        # ---------------------------------------------------------------- 15. reading the equation
        eq = tex(r"\frac{dN}{dt}", "=", "r", "N", r"\Big(1-\frac{N}{K}\Big)", size=64).move_to([X(0.31), Y(0.47), 0])
        g = axes((0.60, 0.25, 0.33, 0.42), [0, 12, 2], [0, 120, 20], x_label="time", y_label="population N", numbers=False)
        ax = g.ax
        ax.x_axis.add_numbers([0, 4, 8, 12], color=C_SLATE, font_size=22)
        curve = ax.plot(lambda t: logistic(t, 0.8, 100), x_range=[0, 12], color=C_ELECTRIC, stroke_width=5)
        kline = DashedLine(ax.c2p(0, 100), ax.c2p(12, 100), color=C_MOSS, stroke_width=3, dash_length=0.12)
        klab = MathTex("K", font_size=40, color=C_MOSS).next_to(kline, LEFT, buff=0.15)
        self.new_page("Reading the **equation**", eq, say="""
            Now read the equation term by term. This is the habit that matters most in this course:
            for every term, ask what it means.""")
        self.step(say="""
            The product r times N says that each individual has offspring at rate r. When the population is
            small this term dominates, and growth is almost exponential.""")
        self.highlight(eq, [2, 3], 0, "growth: each individual\nreproduces at rate r", side=DOWN, label_w=0.24)
        self.step(say="""
            The bracket is a brake. When N is small it is close to one and does nothing. As N approaches K it
            goes to zero, and growth stops.""")
        self.highlight(eq, 4, 2, "brake: equals 0\nwhen N = K", side=UP, label_w=0.16)
        self.step(say="""
            So the population grows fast, slows down, and levels off at the carrying capacity K.
            This S-shaped curve is the logistic curve.""")
        self.play(FadeIn(g), Create(kline), FadeIn(klab), run_time=0.6)
        self.play(Create(curve), run_time=1.6)
        self.live += [g, kline, klab, curve]

        # ---------------------------------------------------------------- 16. why build a model
        spec = [("Explain", "Is a simple mechanism enough to produce what we see?", "Why do insect outbreaks come and go?"),
                ("Predict", "What will happen, with numbers attached?", "How many cases next week?"),
                ("Decide", "Which action leads to a better outcome?", "What vaccination coverage stops an epidemic?")]
        cards = []
        for j, (head, q, ex) in enumerate(spec):
            fx = 0.143 + j * 0.275
            fg, bg = HL[j]
            c_ = panel((fx, 0.25, 0.25, 0.42), fill=bg)
            h_ = txt(f"**{head}**", 20, at=(fx + 0.02, 0.28), color=fg)
            q_ = txt(q, 13, at=(fx + 0.02, 0.36), w=0.21)
            e_ = txt(f"//{ex}//", 11, at=(fx + 0.02, 0.54), w=0.21, color=C_SLATE)
            cards.append(VGroup(c_, h_, q_, e_))
        foot = txt("Prediction is only one reason to model. Epstein (2008) lists sixteen others.", 12,
                   at=(0.143, 0.76), color=C_SLATE)
        self.new_page("Why build a **model**?", say="""
            Why build a model at all? There are three main purposes. To explain: is a simple mechanism enough
            to produce what we observe? To predict: what will happen, with numbers attached? And to decide:
            which action leads to a better outcome?""")
        self.reveal(*cards, lag=0.25, rt=1.2)
        self.step(say="""
            The purpose decides how much detail a model needs. And prediction is only one reason to model:
            Joshua Epstein listed sixteen others, such as guiding which data to collect, or finding tipping points.""")
        self.reveal(foot)

        # ---------------------------------------------------------------- 17. Levins' trade-off
        cx, cy, r = X(0.36), Y(0.50), 1.9
        pts = [np.array([cx, cy + r, 0]), np.array([cx - r * 0.95, cy - r * 0.6, 0]), np.array([cx + r * 0.95, cy - r * 0.6, 0])]
        tri = Polygon(*pts, stroke_color=C_OCEAN, stroke_width=4, fill_color=C_ICE, fill_opacity=1)
        labs = [T("Generality", 15, C_INK, W_BOLD).next_to(pts[0], UP, buff=0.2),
                T("Realism", 15, C_INK, W_BOLD).next_to(pts[1], DOWN, buff=0.25),
                T("Precision", 15, C_INK, W_BOLD).next_to(pts[2], DOWN, buff=0.25)]
        side = txt("No model can be fully **general**, fully **realistic** and fully **precise** at once.\n\n"
                   "Every modeller chooses what to give up.", 15, at=(0.58, 0.33), w=0.34, bcolor=C_OCEAN)
        cite = txt("Levins (1966), The strategy of model building in population biology", 10, at=(0.58, 0.66), w=0.34, color=C_SLATE)
        self.new_page("You cannot have **everything**", say="""
            Richard Levins, a biologist, made an observation in nineteen sixty-six that every modeller meets.""")
        self.play(Create(tri), run_time=1.0)
        self.reveal(*labs, rt=0.5, lag=0.15)
        self.live += [tri]
        self.step(say="""
            No model can be fully general, fully realistic and fully precise at the same time. The logistic
            equation is general, but not realistic. A detailed simulation of one forest is realistic, but says
            little about other forests. You have to choose what to give up.""")
        self.reveal(side, cite)

        # ---------------------------------------------------------------- 18. Box
        qm = T("“", 120, C_GREEN, W_BOLD).move_to([X(0.165), Y(0.30), 0])
        q = para("All models are wrong,\nbut some are **useful**.", 34, w=SW(0.7), color=C_INK, weight=W_LIGHT,
                 bweight=W_BOLD, bcolor=C_OCEAN, at=(0.21, 0.33), ls=1.0)
        who = txt("George E. P. Box, statistician (1979)", 13, at=(0.21, 0.56), color=C_SLATE)
        sub = txt("You cannot make a model true by adding detail. Ask instead whether it is useful, and for what.", 14,
                  at=(0.21, 0.70), w=0.68)
        self.new_page(False, qm, q, who, layout="content_plain", say="""
            The statistician George Box put it in one line. All models are wrong, but some are useful.""")
        self.step(say="""
            The point is practical. You cannot make a model true by adding more and more detail. So instead of
            asking whether a model is true, ask whether it is useful, and for what. This has two consequences,
            and both are less obvious than they sound.""")
        self.reveal(sub)

        # ---------------------------------------------------------------- 19. von Neumann's elephant
        q = para("With four parameters I can fit an elephant,\nand with five I can make him wiggle his trunk.", 24,
                 w=SW(0.74), color=C_INK, weight=W_LIGHT, at=(0.143, 0.30), ls=1.1, slant=ITALIC)
        who = txt("John von Neumann, as recalled by Freeman Dyson (2004)", 12, at=(0.143, 0.47), color=C_SLATE)
        lesson = panel((0.143, 0.60, 0.6, 0.12), fill=C_PEACH)
        lesson_t = box_label("If a model can fit **anything**, a good fit tells you **nothing**.", (0.143, 0.60, 0.6, 0.12), 15,
                             weight=W_NORMAL, bweight=W_BOLD, bcolor=C_EMBER)
        self.new_page("A good fit can be **useless**", q, who, say="""
            First consequence: a model that fits the data can be useless. The physicist Freeman Dyson recalled
            Enrico Fermi quoting John von Neumann: with four parameters I can fit an elephant, and with five
            I can make him wiggle his trunk.""")
        self.step(say="If a model can fit anything, then a good fit tells you nothing. Let's see it happen.")
        self.reveal(VGroup(lesson, lesson_t))

        # ---------------------------------------------------------------- 20. which curve is better?
        rng = np.random.default_rng(1)
        t_obs = np.linspace(0, 10, 12)
        n_obs = logistic(t_obs, 0.8, 100) + rng.normal(0, 4, t_obs.size)
        from scipy.optimize import curve_fit
        (r_fit, k_fit), _ = curve_fit(logistic, t_obs, n_obs, p0=(0.5, 80))
        coef = np.polyfit(t_obs, n_obs, deg=9)
        rmse = lambda p: float(np.sqrt(np.mean((p - n_obs) ** 2)))
        e_log, e_pol = rmse(logistic(t_obs, r_fit, k_fit)), rmse(np.polyval(coef, t_obs))
        tt = np.linspace(10, 11, 2001); t_cross = float(tt[np.argmax(np.polyval(coef, tt) < -18)])

        g = axes((0.16, 0.27, 0.48, 0.53), [0, 13, 1], [-20, 160, 20], x_label="time", y_label="population", numbers=False)
        ax = g.ax
        ax.x_axis.add_numbers([0, 5, 10], color=C_SLATE, font_size=22)
        ax.y_axis.add_numbers([0, 50, 100, 150], color=C_SLATE, font_size=22)
        band = Rectangle(width=ax.c2p(10, 0)[0] - ax.c2p(0, 0)[0], height=ax.c2p(0, 160)[1] - ax.c2p(0, -20)[1],
                         fill_color=C_SILVER, fill_opacity=1, stroke_width=0).move_to(ax.c2p(5, 70)).set_z_index(-8)
        band_l = T("observed", 10, C_SLATE).next_to(band, UP, buff=0.05).align_to(band, LEFT).shift(RIGHT * 0.1 + DOWN * 0.35)
        dots = VGroup(*[Dot(ax.c2p(a, b), radius=0.07, color=C_INK) for a, b in zip(t_obs, n_obs)])
        c_log = ax.plot(lambda t: logistic(t, r_fit, k_fit), x_range=[0, 10], color=C_ELECTRIC, stroke_width=5)
        c_log2 = ax.plot(lambda t: logistic(t, r_fit, k_fit), x_range=[10, 13], color=C_ELECTRIC, stroke_width=5)
        c_pol = ax.plot(lambda t: np.polyval(coef, t), x_range=[0, 10, 0.01], color=C_EMBER, stroke_width=5)
        c_pol2 = ax.plot(lambda t: np.polyval(coef, t), x_range=[10, t_cross, 0.002], color=C_EMBER, stroke_width=5)
        leg1 = txt(f"**Logistic model**\n2 parameters, a mechanism\nerror on the data: **{e_log:.1f}**", 12, at=(0.70, 0.27), w=0.25, color=C_ELECTRIC)
        leg2 = txt(f"**Polynomial, degree 9**\n10 parameters, no mechanism\nerror on the data: **{e_pol:.1f}**", 12, at=(0.70, 0.43), w=0.25, color=C_EMBER)
        moral = panel((0.70, 0.62, 0.25, 0.17), fill=C_PEACH)
        moral_t = para("A good fit is evidence only if the model **could have failed**.", 13, w=SW(0.22), color=C_INK,
                       bcolor=C_EMBER, box=(0.70, 0.62, 0.25, 0.17), valign="mid", inset=0.18)
        self.new_page("Which curve is **better**?", g, band, band_l, dots, layout="content", say="""
            Here are twelve noisy measurements of a growing population, taken between time zero and time ten.""")
        self.step(say="""
            The logistic model has two parameters and a mechanism behind it. Fitted to the data, its typical
            error is about two point four.""")
        self.play(Create(c_log), FadeIn(leg1), run_time=1.2); self.live += [c_log, leg1]
        self.step(say="""
            A polynomial of degree nine has ten parameters and no mechanism at all. Its error is smaller:
            one point four. So which curve is better? Think about it for a moment.""")
        self.play(Create(c_pol), FadeIn(leg2), run_time=1.4); self.live += [c_pol, leg2]
        self.step(say="""
            Now step just outside the data. The logistic curve levels off, as a population should.
            The polynomial dives below zero: a negative population, a few moments after the last measurement.""")
        self.play(Create(c_log2), Create(c_pol2), run_time=1.6); self.live += [c_log2, c_pol2]
        self.step(say="""
            The polynomial could fit any twelve points, so its good fit was no evidence at all. A good fit counts
            as evidence only if the model could have failed to fit. That is why we prefer few parameters,
            each with a mechanism behind it.""")
        self.reveal(VGroup(moral, moral_t))

        # ---------------------------------------------------------------- 21. wrong numbers, right message
        eq = tex("R_0", "=", r"\frac{\beta}{\gamma}", size=88).move_to([X(0.32), Y(0.45), 0])
        claim = tex(r"R_0 > 1", r"\;\Longleftrightarrow\;", r"\text{the epidemic grows}", size=44).move_to([X(0.36), Y(0.84), 0])
        card_ = panel((0.58, 0.25, 0.36, 0.5), fill=C_SILVER)
        c1 = txt("**SIR model** (Kermack and McKendrick, 1927)\nAssumes everyone meets everyone. Its case counts are often wrong; its threshold is right.",
                 12, at=(0.60, 0.28), w=0.32, ls=1.15)
        c2 = txt("**Lorenz (1963)**\nFar too crude to forecast the weather. Right that a deterministic system can be unpredictable.",
                 12, at=(0.60, 0.52), w=0.32, ls=1.15)
        self.new_page("Wrong numbers, right **message**", eq, say="""
            Second consequence: a model that gets the numbers wrong can still be useful. In the SIR model of
            epidemics, the basic reproduction number R nought is beta over gamma.""")
        self.step(say="Beta is the rate at which one infected person infects others.")
        self.highlight(eq, eq[2][0], 0, "infections per case\nper day", side=UP, label_w=0.18)
        self.step(say="And gamma is the rate at which infected people recover.")
        self.highlight(eq, eq[2][2], 1, "recoveries\nper day", side=DOWN, label_w=0.18, buff=0.12)
        self.step(say="""
            The epidemic grows exactly when R nought is larger than one. The model assumes that everyone meets
            everyone at random, so its case counts are often wrong. But this threshold, and the idea that
            vaccination can push R nought below one, are right. You will derive them in session five.""")
        self.reveal(claim, VGroup(card_, c1, c2), lag=0.3, rt=1.0)

        # ---------------------------------------------------------------- 22. one equation is enough (budworm teaser)
        eq = tex(r"\frac{dN}{dt}", "=", r"rN\Big(1-\frac{N}{K}\Big)", "-", r"\frac{BN^2}{A^2+N^2}", size=70).move_to([X(0.53), Y(0.42), 0])
        top = txt("The spruce budworm: decades of quiet, then a sudden outbreak that strips the forest.", 14,
                  at=(0.143, 0.22), w=0.82)
        bottom = txt("Ludwig, Jones and Holling (1978): this single equation explains the pattern.  **Next session.**", 12,
                     at=(0.143, 0.78), w=0.75, color=C_SLATE, bcolor=C_OCEAN)
        self.new_page("One equation is **enough**", top, eq, say="""
            Box also argued for parsimony: use the fewest parameters that still capture the effect. Here is a
            preview of next session. The spruce budworm is an insect that stays rare for decades and then
            suddenly explodes, stripping the fir forests of Canada.""")
        self.step(say="The first part of the equation is exactly the logistic growth we just met.")
        self.highlight(eq, 2, 0, "logistic growth\n(today)", side=DOWN, label_w=0.18)
        self.step(say="""
            The second part is new: birds eat the budworms, but they only switch to them once budworms are
            common enough. One equation with four parameters explains outbreaks and collapse.
            That is our first real model, next session.""")
        self.highlight(eq, 4, 2, "eaten by birds", side=DOWN, label_w=0.18)
        self.reveal(bottom)

        # ---------------------------------------------------------------- 23. ideas that keep coming back
        rows = [("Equilibria and stability", [2, 5, 7]),
                ("Thresholds and bifurcations", [4, 5, 7, 11, 13, 20, 31]),
                ("Separation of timescales", [4, 9]),
                ("Order from local rules", [11, 13, 29]),
                ("Randomness and averaging", [15, 16, 26])]
        lines = []
        for j, (idea, ss) in enumerate(rows):
            fy = 0.25 + j * 0.105
            name = txt(f"**{idea}**", 15, at=(0.143, fy + 0.012))
            chips = VGroup()
            for m, s_ in enumerate(ss):
                c = Circle(radius=0.27, stroke_color=C_GREEN, stroke_width=4, fill_color=WHITE, fill_opacity=1)
                c.move_to([X(0.50 + m * 0.055), Y(fy + 0.03), 0])
                chips.add(VGroup(c, T(str(s_), 11, C_INK, W_BOLD).move_to(c)))
            lines.append(VGroup(name, chips))
        cap = txt("Numbers are the sessions where each idea appears.", 11, at=(0.143, 0.80), color=C_SLATE)
        self.new_page("Ideas that keep **coming back**", say="""
            Here is the table to keep in mind for the whole semester. Five mathematical ideas, and the sessions
            where they appear. Thresholds and bifurcations alone come back seven times: in forests, epidemics,
            chemical clocks, fireflies, flocks, animal coats and traffic jams.""")
        self.reveal(*lines, cap, lag=0.15, rt=1.4)

        # ---------------------------------------------------------------- 24. good enough?
        qs = [("Purpose", "Which question should it answer?"), ("Assumptions", "Can you list them? Which is weakest?"),
              ("Sensitivity", "Does the conclusion survive small changes?"), ("Data", "Does it match data it was not fitted to?"),
              ("Limits", "Is it right in cases you already understand?")]
        cards = []
        for j, (head, q) in enumerate(qs):
            fx = 0.143 + j * 0.163
            c_ = panel((fx, 0.27, 0.148, 0.38), fill=C_ICE if j % 2 == 0 else C_PALE)
            n_ = T(str(j + 1), 30, C_OCEAN, W_BOLD).move_to([X(fx + 0.074), Y(0.33), 0])
            h_ = box_label(f"**{head}**", (fx, 0.39, 0.148, 0.06), 13, color=C_INK)
            q_ = para(q, 11, w=SW(0.13), color=C_INK, align="c", at=(fx + 0.009, 0.47))
            cards.append(VGroup(c_, n_, h_, q_))
        foot = txt("There is no general rule. Ask these five questions every time.", 13, at=(0.143, 0.74), color=C_OCEAN, weight=W_MED)
        self.new_page("Is my model good **enough**?", say="""
            So when is a model good enough? There is no general rule, but there are five questions you can ask
            every time. What is its purpose? Can you list its assumptions, and which one is weakest? Does the
            conclusion survive small changes? Does it match data it was not fitted to? And does it give the right
            answer in simple cases you already understand?""")
        self.reveal(*cards, foot, lag=0.15, rt=1.4)
