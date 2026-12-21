"""Session 2, part B: the model and its nondimensionalization (pages 5-12, about 27 minutes)."""
from course.lecture import *


def tint(m, color, buff=0.08):
    return SurroundingRectangle(m, buff=buff, corner_radius=0.08, stroke_width=0, fill_color=color, fill_opacity=1).set_z_index(-5)


class S02Model(Lecture):
    first_page = 5

    def build(self):
        # ---------------------------------------------------------------- 5. divider
        k_ = txt("PART 1", 12, at=(0.55, 0.30), color=C_MOSS, weight=W_BOLD)
        t_ = para("BUILDING\nTHE **MODEL**", 40, w=SW(0.4), color=C_INK, weight=W_LIGHT, bweight=W_BOLD, bcolor=C_OCEAN,
                  ls=0.9, at=(0.55, 0.36))
        s_ = txt("Growth against predation.", 16, at=(0.55, 0.61), color=C_SLATE)
        self.new_page(False, k_, t_, s_, layout="divider", say="""
            Part one: building the model. Two processes compete: the budworm grows, and birds eat it.""")

        # ---------------------------------------------------------------- 6. the equation
        eq = tex(r"\frac{dN}{dt}", "=", r"RN\Big(1-\frac{N}{K}\Big)", "-", r"\frac{BN^2}{A^2+N^2}", size=72)
        eq.move_to([X(0.53), Y(0.47), 0])
        foot = txt("Four parameters, all positive:  **R**  growth rate,  **K**  carrying capacity,  **B**  maximum predation,  "
                   "**A**  predation scale", 13, at=(0.143, 0.80), w=0.80, color=C_SLATE, bcolor=C_INK)
        self.new_page("The budworm **equation**", eq, say="""
            Here is the whole model, in the form used by Ludwig, Jones and Holling in nineteen seventy-eight.
            Let's read it term by term, as we learned in session one.""")
        self.step(say="On the left, the rate of change of the budworm density N.")
        self.highlight(eq, 0, 3, "rate of change\nof density", side=UP, label_w=0.16)
        self.step(say="""
            The first term is our old friend, logistic growth. With no predators, the budworm grows at rate R up
            to a carrying capacity K. And K is set by the amount of foliage, so this is where the forest enters.""")
        self.highlight(eq, 2, 0, "logistic growth\nK set by the foliage", side=DOWN, label_w=0.2)
        self.step(say="""
            The second term is subtracted: it is the death rate due to predators, mostly birds. Four parameters
            in total. Let's look at the predation term more closely.""")
        self.highlight(eq, 4, 2, "eaten by birds", side=DOWN, label_w=0.16)
        self.reveal(foot)

        # ---------------------------------------------------------------- 7. the predation term
        eq = tex("p(N)", "=", "B", r"\,\frac{N^2}{A^2+N^2}", size=60).move_to([X(0.33), Y(0.36), 0])
        g = axes((0.60, 0.27, 0.32, 0.42), [0, 6, 1], [0, 1.2, 0.5], x_label="density N / A", y_label="p(N) / B",
                 numbers=False)
        ax = g.ax
        ax.x_axis.add_numbers([0, 1, 2, 4, 6], color=C_SLATE, font_size=22)
        ax.y_axis.add_numbers([0.5, 1], color=C_SLATE, font_size=22, num_decimal_places=1)
        curve = ax.plot(lambda x: x ** 2 / (1 + x ** 2), x_range=[0, 6, 0.02], color=C_ELECTRIC, stroke_width=5)
        bline = DashedLine(ax.c2p(0, 1), ax.c2p(6, 1), color=C_MOSS, stroke_width=3, dash_length=0.12)
        half = Dot(ax.c2p(1, 0.5), radius=0.08, color=C_EMBER)
        half_l = DashedLine(ax.c2p(1, 0), ax.c2p(1, 0.5), color=C_EMBER, stroke_width=3, dash_length=0.08)
        half_t = T("N = A: half of B", 12, C_EMBER, W_MED).next_to(half, RIGHT, buff=0.15)
        self.new_page("Birds: **saturation** and **switching**", eq, g, say="""
            The predation term is p of N equals B times N squared over A squared plus N squared.""")
        self.step(say="""
            B is a ceiling. A bird can only eat so many caterpillars a day, and the number of birds is limited by
            their territories. So when budworms are abundant, predation saturates at the maximum rate B.""")
        self.highlight(eq, 2, 1, "maximum rate", side=UP, label_w=0.14)
        self.play(Create(curve), Create(bline), run_time=1.4); self.live += [curve, bline]
        self.step(say="""
            The fraction is a switch. When budworms are rare, it behaves like N squared, so it is almost zero: the
            birds eat other things and only meet a budworm by accident. As budworms become common, the birds
            learn to look for them, and the switch turns on.""")
        self.highlight(eq, 3, 0, "switch: near 0 when N is small,\nnear 1 when N is large", side=DOWN, label_w=0.24)
        self.step(say="""
            The parameter A tells you where the switch is: at a density equal to A, predation is exactly half of
            its maximum.""")
        self.play(Create(half_l), FadeIn(half), FadeIn(half_t), run_time=0.8); self.live += [half_l, half, half_t]

        # ---------------------------------------------------------------- 8. functional responses
        g = axes((0.16, 0.27, 0.42, 0.48), [0, 6, 1], [0, 1.2, 0.5], x_label="prey density", y_label="eaten per predator",
                 numbers=False)
        ax = g.ax
        c1 = ax.plot(lambda x: min(x / 2, 1), x_range=[0, 6, 0.01], color=C_SLATE, stroke_width=4)
        c2 = ax.plot(lambda x: x / (1 + x), x_range=[0, 6, 0.02], color=C_MOSS, stroke_width=4)
        c3 = ax.plot(lambda x: x ** 2 / (1 + x ** 2), x_range=[0, 6, 0.02], color=C_ELECTRIC, stroke_width=6)
        l1 = T("I", 15, C_SLATE, W_BOLD).next_to(ax.c2p(1.4, 0.7), UP + LEFT, buff=0.05)
        l2 = T("II", 15, C_MOSS, W_BOLD).next_to(ax.c2p(0.5, 0.33), UP + LEFT, buff=0.08)
        l3 = T("III", 15, C_ELECTRIC, W_BOLD).next_to(ax.c2p(1.6, 0.72), DOWN + RIGHT, buff=0.12)
        rows = txt("**Type I**  linear up to a limit\n\n**Type II**  saturates: handling time\n\n"
                   "**Type III**  sigmoid: switching, learning", 14, at=(0.64, 0.30), w=0.30, ls=1.0, bcolor=C_OCEAN)
        why = panel((0.64, 0.58, 0.30, 0.17), fill=C_ICE)
        why_t = para("Only type III leaves a **refuge**: rare budworms are almost ignored.", 14, w=SW(0.27), color=C_INK,
                     bcolor=C_OCEAN, box=(0.64, 0.58, 0.30, 0.17), valign="mid", inset=0.18)
        cite = txt("Holling (1959), Canadian Entomologist", 12, at=(0.64, 0.79), color=C_SLATE)
        self.new_page("Three ways to **eat**", g, say="""
            The ecologist Buzz Holling classified how the feeding rate of a predator depends on prey density.
            He found three basic shapes.""")
        self.play(Create(c1), FadeIn(l1), run_time=0.8); self.live += [c1, l1]
        self.play(Create(c2), FadeIn(l2), run_time=0.8); self.live += [c2, l2]
        self.play(Create(c3), FadeIn(l3), run_time=0.8); self.live += [c3, l3]
        self.reveal(rows, cite)
        self.step(say="""
            Type one is linear up to a limit. Type two saturates, because each prey takes time to handle. Type
            three is the sigmoid of the budworm model. The difference that matters is at low density: with
            type three, rare budworms are almost ignored. That will give the budworm a refuge.""")
        self.reveal(VGroup(why, why_t))

        # ---------------------------------------------------------------- 9. what is left out
        def column(fx, head, col, tint_, items):
            c_ = panel((fx, 0.25, 0.38, 0.44), fill=tint_)
            h_ = txt(f"**{head}**", 15, at=(fx + 0.03, 0.28), color=col)
            b_ = txt("\n".join(items), 14, at=(fx + 0.03, 0.36), w=0.33, ls=1.35)
            return VGroup(c_, h_, b_)
        keep = column(0.143, "IN THE MODEL", C_MOSS, C_PALE, ["Logistic growth on the foliage", "Predation by birds, type III"])
        drop = column(0.56, "LEFT OUT", C_EMBER, C_PEACH, ["Weather", "Age structure of the larvae", "Parasites and disease",
                                                          "Dispersal between stands", "The forest itself (for now)"])
        quote = txt("“Our final conclusions are not dependent upon the specific form of the equation, but only upon its "
                    "qualitative properties.”  Ludwig, Jones and Holling (1978), p. 317", 13, at=(0.143, 0.75), w=0.8,
                    color=C_SLATE, slant=ITALIC)
        self.new_page("A deliberate **simplification**", keep, drop, say="""
            As in session one, the model is a deliberate simplification. It keeps two processes: growth on the
            foliage, and predation by birds. It leaves out the weather, the age structure of the larvae, parasites
            and disease, dispersal, and, for now, the forest itself.""")
        self.step(say="""
            The authors chose the simplest formulas with the right shapes, and they say clearly that their
            conclusions depend only on those shapes, not on the exact formulas. Keep that in mind: it is a claim
            we can test.""")
        self.reveal(quote)

        # ---------------------------------------------------------------- 10. removing the units
        units = txt("**N, K, A**   density\n**R**   1 / time\n**B**   density / time", 15, at=(0.143, 0.27), w=0.3, ls=1.25)
        count = panel((0.143, 0.50, 0.30, 0.13), fill=C_ICE)
        count_t = box_label("4 parameters – 2 units\n= **2 dimensionless groups**", (0.143, 0.50, 0.30, 0.13), 14,
                            weight=W_NORMAL, bweight=W_BOLD, bcolor=C_OCEAN)
        sub = tex("N", "=", "A", r"\,x", r",\qquad t", "=", r"\frac{A}{B}", r"\,\tau", size=60).move_to([X(0.70), Y(0.33), 0])
        rule = txt("Choose the scales so that the predation term has **no parameters** left.", 14, at=(0.50, 0.66), w=0.42,
                   bcolor=C_OCEAN)
        self.new_page("Removing the **units**", units, say="""
            Four parameters is too many to think about. So we remove the units. List them: N, K and A are
            densities, R is one over time, and B is a density per unit time.""")
        self.step(say="""
            Two independent units, density and time. By the Buckingham Pi theorem from session one, four
            parameters minus two units leaves two dimensionless groups.""")
        self.reveal(VGroup(count, count_t))
        self.step(say="""
            We measure density in units of A, the scale where the birds switch on.""")
        self.reveal(sub)
        self.highlight(sub, 2, 0, "density scale", side=DOWN, label_w=0.14)
        self.step(say="""
            And we measure time in units of A over B: the time the birds, eating flat out, need to remove a
            population of size A. These are Strogatz's choices: they push every parameter out of the predation
            term.""")
        self.highlight(sub, 6, 2, "time scale", side=DOWN, label_w=0.14)
        self.reveal(rule)

        # ---------------------------------------------------------------- 11. the dimensionless model
        eq = tex(r"\frac{dx}{d\tau}", "=", "r", "x", r"\Big(1-", r"\frac{x}{k}", r"\Big)", "-", r"\frac{x^2}{1+x^2}", size=76)
        eq.move_to([X(0.53), Y(0.45), 0])
        defs = tex(r"x=\frac{N}{A},\quad \tau=\frac{B}{A}\,t,\quad r=\frac{RA}{B},\quad k=\frac{K}{A}", size=40)
        defs.move_to([X(0.53), Y(0.80), 0])
        self.new_page("Two parameters **left**", eq, say="""
            After dividing by B, this is what is left. The same model, with two parameters instead of four.""")
        self.step(say="""
            Little r compares the growth of the budworm with the appetite of the birds: it is the growth rate of a
            population of size A, divided by the maximum predation rate.""")
        self.highlight(eq, 2, 0, "growth against\nappetite", side=DOWN, label_w=0.16)
        self.step(say="""
            Little k is the carrying capacity, measured in units of A. It says how many budworms the foliage can
            feed, compared with the density where birds switch on.""")
        self.highlight(eq, 5, 1, "capacity k\nin units of A", side=UP, label_w=0.16)
        self.step(say="""
            And the predation term has no parameters at all. It is the same curve whatever the forest. This will
            make the analysis almost a drawing exercise.""")
        self.highlight(eq, 8, 2, "no parameters", side=DOWN, label_w=0.16)
        self.reveal(defs)

        # ---------------------------------------------------------------- 12. where the forest hides
        eq = tex("r", "=", r"\frac{R\,\alpha'}{B}", r"\,S", r",\qquad k", "=", r"\frac{K'}{\alpha'}", size=64)
        eq.move_to([X(0.45), Y(0.36), 0])
        why = txt("Food and bird searching both scale with the branch area **S** of the stand: K and A are "
                  "densities per branch times S (Ludwig, Jones and Holling 1978, p. 323).", 13, at=(0.143, 0.55), w=0.8,
                  color=C_SLATE, bcolor=C_INK)
        est = txt("Their field estimates: **k** between 50 and 300; **r** between 1.1 and 3.8 in a mature forest.", 13,
                  at=(0.143, 0.66), w=0.8, color=C_SLATE, bcolor=C_INK)
        msg = panel((0.143, 0.75, 0.80, 0.09), fill=C_PALE)
        msg_t = box_label("A growing forest slowly **raises r**. Hold that thought until session 4.", (0.143, 0.75, 0.80, 0.09),
                          14, weight=W_NORMAL, bweight=W_BOLD, bcolor=C_MOSS)
        self.new_page("Where the **forest** hides", eq, say="""
            One more look at the two groups, because the forest is hiding inside them.""")
        self.step(say="""
            Both the food and the birds' search area grow with the branch area of the stand, which we call S.
            Write K and A as densities per branch times S, and the S cancels in k, but not in r. Counting S,
            that is five quantities, and still only two groups.""")
        self.highlight(eq, 3, 1, "branch area\nof the forest", side=DOWN, label_w=0.16)
        self.reveal(why, est)
        self.step(say="""
            So as the forest grows, little r slowly increases, while little k stays put. Hold that thought: it is
            the key to the outbreaks in session four.""")
        self.reveal(VGroup(msg, msg_t))
