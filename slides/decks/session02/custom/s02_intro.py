"""Session 2, part A: cover, recap and the budworm puzzle (pages 1-4, about 8 minutes)."""
from course.lecture import *


class S02Intro(Lecture):
    first_page = 1
    layout_name = "cover"

    def build(self):
        # ---------------------------------------------------------------- 1. cover
        kicker = txt("BACHELOR IN APPLIED MATHEMATICS  ·  2026–27", 12, at=(0.47, 0.25), color=C_MOSS, weight=W_BOLD)
        ttl = para("MATHEMATICAL\n**MODELING**", 40, w=SW(0.46), color=C_INK, weight=W_LIGHT, bweight=W_BOLD,
                   bcolor=C_OCEAN, ls=0.9, at=(0.47, 0.31))
        sub = txt("Session 2 · A first model: the spruce budworm", 17, at=(0.47, 0.585), w=0.46)
        who = txt("David Gómez-Ullate  ·  Daniel Precioso", 12, at=(0.47, 0.72), color=C_SLATE)
        self.new_page(False, kicker, ttl, sub, who, layout="cover", number=False, say="""
            Welcome back. Today we build our first real model: a single equation for an insect that lives in the
            fir forests of Canada. Along the way we will meet techniques that we use all semester.""")

        # ---------------------------------------------------------------- 2. today
        stages = [("Formulate", "one term\nper process", True), ("Rescale", "four parameters\nbecome two", True),
                  ("Analyse", "equilibria and\nstability", True), ("Simulate", "next session,\nin the lab", False),
                  ("Validate", "", False), ("Criticize", "what the model\ncannot do", True)]
        cards = []
        for k, (head, line, on) in enumerate(stages):
            fx = 0.143 + k * 0.135
            fg, bg = (C_OCEAN, C_ICE) if on else (C_SLATE, C_SILVER)
            c_ = panel((fx, 0.30, 0.122, 0.30), fill=bg)
            n_ = T(str(k + 1), 26, fg, W_BOLD).move_to([X(fx + 0.061), Y(0.36), 0])
            h_ = para(f"**{head}**", 12 if len(head) > 10 else 13, w=SW(0.115), color=fg, align="c", at=(fx + 0.0035, 0.42))
            l_ = para(line, 12, w=SW(0.115), color=C_INK, align="c", at=(fx + 0.0035, 0.49))
            cards.append(VGroup(c_, n_, h_, l_))
        foot = txt("Session 1 gave us the loop. Today we go round it with a real model.", 14, at=(0.143, 0.70), color=C_SLATE)
        self.new_page("**Today**", *cards, say="""
            In session one we drew the modelling loop. Today we go round most of it with a real model. We formulate
            it, writing one term for each process. We remove the units, so that four parameters become two. We
            analyse it, finding where the population can rest and whether it stays there. Simulation comes next
            session, in the lab. And at the end we ask what the model cannot do.""")
        self.reveal(foot)

        # ---------------------------------------------------------------- 3. the puzzle
        g = axes((0.16, 0.27, 0.46, 0.44), [0, 100, 20], [0, 1.2, 0.5], x_label="time (years)", y_label="budworm density",
                 numbers=False)
        ax = g.ax
        ax.x_axis.add_numbers([0, 20, 40, 60, 80, 100], color=C_SLATE, font_size=22)

        def burst(t):
            return 0.04 + np.exp(-((t - 34) ** 2) / 10) + np.exp(-((t - 74) ** 2) / 10)
        curve = ax.plot(burst, x_range=[0, 100, 0.2], color=C_ELECTRIC, stroke_width=5)
        sch = txt("schematic, not data", 12, at=(0.33, 0.235), color=C_SLATE)
        facts = txt("**Decades** at low density\n\n**A few years** to strip the forest\n\n**Collapse**, then the forest regrows\n\n"
                    "Repeats every **35–40 years**", 14, at=(0.67, 0.30), w=0.27, ls=1.0, bcolor=C_OCEAN)
        q = panel((0.143, 0.81, 0.80, 0.07), fill=C_PEACH)
        q_t = box_label("An outside cause every 40 years, or outbreaks **by themselves**?",
                        (0.143, 0.81, 0.80, 0.07), 14, weight=W_NORMAL, bweight=W_BOLD, bcolor=C_EMBER)
        self.new_page("The budworm **puzzle**", g, sch, say="""
            The spruce budworm is a moth. Its caterpillars eat the needles of balsam fir. For decades you hardly
            find any.""")
        self.play(Create(curve), run_time=2.0); self.live += [curve]
        self.step(say="""
            Then, within a few years, their density rises by several orders of magnitude, they strip the forest,
            and most of the mature firs die. The population collapses and the forest regrows. In New Brunswick
            this has repeated every thirty-five to forty years for about two centuries.""")
        self.reveal(facts)
        self.step(say="""
            Nothing outside the forest has a forty-year rhythm. So here is the question: can the budworm and its
            forest produce outbreaks by themselves?""")
        self.reveal(VGroup(q, q_t))

        # ---------------------------------------------------------------- 4. fast and slow
        x0, x1 = 0.20, 0.90                 # log10(years) from -1 to 3

        def fx_of(years):
            return x0 + (np.log10(years) + 1) / 4 * (x1 - x0)
        base = line_f((x0, 0.66), (x1, 0.66), C_SLATE, 1.2)
        ticks, tlabs = [], []
        for yv, lab in [(0.1, "1 month"), (1, "1 year"), (10, "10 years"), (100, "100 years"), (1000, "1000 years")]:
            ticks.append(line_f((fx_of(yv), 0.65), (fx_of(yv), 0.67), C_SLATE, 1.2))
            tlabs.append(box_label(lab, (fx_of(yv) - 0.06, 0.69, 0.12, 0.04), 12, color=C_SLATE, weight=W_NORMAL))
        rows = [("Budworm grows", 0.08, 1.0, C_EMBER, C_PEACH, 0.30, "months"),
                ("Foliage recovers", 7, 10, C_MOSS, C_PALE, 0.42, "7–10 years"),
                ("Trees live", 100, 150, C_OCEAN, C_ICE, 0.54, "100–150 years")]
        bars = []
        for name, a, b, fg, bg, fy, rng in rows:
            nm = txt(f"**{name}**", 14, at=(0.143, fy - 0.005), color=fg)
            bar = rrect(fx_of(a), fy + 0.045, max(fx_of(b) - fx_of(a), 0.012), 0.035, fill=fg, stroke=None, adj=0.4)
            rl = txt(rng, 12, at=(fx_of(b) + 0.012, fy + 0.04), color=fg)
            bars.append(VGroup(nm, bar, rl))
        msg = panel((0.143, 0.77, 0.80, 0.08), fill=C_ICE)
        msg_t = box_label("For the budworm, the forest is **frozen**: treat it as fixed parameters.", (0.143, 0.77, 0.80, 0.08),
                          14, weight=W_NORMAL, bweight=W_BOLD, bcolor=C_OCEAN)
        self.new_page("Fast and **slow**", base, *ticks, *tlabs, say="""
            Ludwig, Jones and Holling started from timescales. Look at this axis: it goes from one month to a
            thousand years, and each tick is ten times the previous one.""")
        self.step(say="""
            The budworm can multiply its density in months. The trees need seven to ten years to replace their
            foliage, and they live a hundred to a hundred and fifty years.""")
        self.reveal(*bars, lag=0.4, rt=1.6)
        self.step(say="""
            So, as far as the budworm is concerned, the forest hardly changes. We freeze it: the forest becomes a
            set of fixed parameters, and we write one equation for the budworm alone. In session four we let the
            forest move again.""")
        self.reveal(VGroup(msg, msg_t))
