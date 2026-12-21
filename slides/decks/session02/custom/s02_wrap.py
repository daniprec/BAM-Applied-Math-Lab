"""Session 2, part D: exercise, limits of the model, exit question and references (pages 21-24, about 15 minutes)."""
from course.lecture import *


class S02Wrap(Lecture):
    first_page = 21

    def build(self):
        # ---------------------------------------------------------------- 21. exercise
        eq = tex(r"r\Big(1-\frac{x}{k}\Big)=\frac{x}{1+x^2}", size=52).move_to([X(0.33), Y(0.30), 0])
        task = txt("**1.** Take k = 10. From the graph only, how many fixed points are there for r = 0.3? "
                   "For r = 0.65? Which stable state is each?\n\n"
                   "**2.** With r = 0.5, the budworm sits at the refuge x = 0.68. What is the smallest sudden "
                   "increase that starts an outbreak? Convert it to larvae per acre, with A = 28 200 larvae per acre.",
                   14, at=(0.143, 0.42), w=0.52, ls=1.1)
        clock = VGroup(Circle(radius=1.05, stroke_color=C_GREEN, stroke_width=8, fill_color=C_PALE, fill_opacity=1),
                       T("6", 54, C_OCEAN, W_BOLD).shift(UP * 0.12), T("minutes", 12, C_SLATE).shift(DOWN * 0.5))
        clock.move_to([X(0.80), Y(0.40), 0])
        pairs = box_label("**In pairs**", (0.70, 0.58, 0.2, 0.06), 15, color=C_INK)
        sol = txt("Solutions on the course website: Fixed Points and Stability, exercise 3; Bistability, exercise 1.", 11,
                  at=(0.143, 0.82), w=0.8, color=C_SLATE)
        self.new_page("Your **turn**", eq, task, clock, pairs, sol, say="""
            Your turn, in pairs, for six minutes. First: with k equal to ten, use only the graph of the line
            against the hump to count the fixed points for r equals point three and for r equals point six five.
            Second: with r equals one half, the budworm sits at the refuge. How big a sudden increase do you need
            to start an outbreak? Give the answer in larvae per acre.""")

        # ---------------------------------------------------------------- 22. what the model cannot do
        c1 = panel((0.143, 0.25, 0.38, 0.30), fill=C_PEACH)
        c1_t = para("**The outbreak never ends.**\nWith r and k fixed, the outbreak state is stable.", 14, w=SW(0.34),
                    color=C_INK, bcolor=C_EMBER, box=(0.143, 0.25, 0.38, 0.30), valign="mid", inset=0.2)
        c2 = panel((0.56, 0.25, 0.38, 0.30), fill=C_PEACH)
        c2_t = para("**No cycles in one dimension.**\nSolutions are monotone: to come back down, x would have to "
                    "cross a fixed point.", 14, w=SW(0.34), color=C_INK, bcolor=C_EMBER, box=(0.56, 0.25, 0.38, 0.30),
                    valign="mid", inset=0.2)
        fix = panel((0.143, 0.61, 0.80, 0.09), fill=C_ICE)
        fix_t = box_label("To get the 40-year cycle, the **forest** must become a variable: session 4.",
                          (0.143, 0.61, 0.80, 0.09), 15, weight=W_NORMAL, bweight=W_BOLD, bcolor=C_OCEAN)
        roy = txt("Not the only explanation: Royama (1984) reads decades of field data as a long oscillation driven by "
                  "parasites and disease. Models compete; data decide.", 12, at=(0.143, 0.76), w=0.80, color=C_SLATE)
        self.new_page("What the model **cannot** do", c1, c1_t, c2, c2_t, say="""
            Now the criticism step of the loop. With r and k fixed, the outbreak state is stable, so the outbreak
            never ends. And a one-variable model cannot cycle at all: to come back down, the population would have
            to cross a fixed point, which is impossible.""")
        self.step(say="""
            The real outbreaks end because the budworm destroys its own food. So the forest must become a second
            variable. That is session four.""")
        self.reveal(VGroup(fix, fix_t))
        self.step(say="""
            And be honest about the alternatives. Royama, working with decades of data from New Brunswick, argued
            that the outbreaks are a long oscillation driven by parasites and disease, rather than switches between
            two equilibria. Bistability is still a common mechanism for sudden shifts in lakes, reefs and forests.
            Models compete, and data decide.""")
        self.reveal(roy)

        # ---------------------------------------------------------------- 23. before you leave
        q_card = panel((0.143, 0.24, 0.80, 0.2), fill=C_ICE)
        q_head = txt("**EXIT QUESTION**", 11, at=(0.165, 0.265), color=C_ELECTRIC)
        q = txt("With r = 0.5 and k = 10 the budworm sits at the refuge, x = 0.68. Name two different ways an outbreak "
                "could start.", 16, at=(0.165, 0.315), w=0.75)
        nxt = txt("**Next session (lab):** solve_ivp, the budworm in code, and a Streamlit app. Bring a laptop with "
                  "the Python environment working.", 14, at=(0.143, 0.52), w=0.80)
        read = txt("**Reading:** Strogatz, //Nonlinear Dynamics and Chaos//, Sections 2.2–2.4 and 3.7  ·  "
                   "Ludwig, Jones and Holling (1978), pp. 315–320", 13, at=(0.143, 0.63), w=0.8)
        web = txt("Notes and exercises: **The Spruce Budworm Model**, **Fixed Points and Stability**, **Bistability** "
                  "on the course website", 12, at=(0.143, 0.73), w=0.8, color=C_SLATE, bcolor=C_OCEAN)
        self.new_page("Before you **leave**", q_card, q_head, q, nxt, read, web, say="""
            Before you leave, one question: with r equals one half and k equals ten, the budworm sits at the
            refuge. Name two different ways an outbreak could start. Next session is a lab: we solve these
            equations numerically, put the budworm in code, and build a small app. Please bring a laptop with the
            Python environment already working. For reading, Strogatz sections two point two to two point four and
            three point seven, and the first pages of Ludwig, Jones and Holling. Thank you, and see you next time.""")

        # ---------------------------------------------------------------- 24. references
        refs = [
            "Holling, C. S. (1959). Some characteristics of simple types of predation and parasitism. //The Canadian Entomologist//, 91, 385–398.",
            "Ludwig, D., Jones, D. D. and Holling, C. S. (1978). Qualitative analysis of insect outbreak systems: the spruce budworm and forest. //J. Animal Ecology//, 47, 315–332.",
            "May, R. M. (1977). Thresholds and breakpoints in ecosystems with a multiplicity of stable states. //Nature//, 269, 471–477.",
            "Murray, J. D. (2002). //Mathematical Biology I: An Introduction//, 3rd ed., Section 1.2. Springer.",
            "Royama, T. (1984). Population dynamics of the spruce budworm //Choristoneura fumiferana//. //Ecological Monographs//, 54, 429–462.",
            "Scheffer, M., Carpenter, S., Foley, J. A., Folke, C. and Walker, B. (2001). Catastrophic shifts in ecosystems. //Nature//, 413, 591–596.",
            "Strogatz, S. H. (2024). //Nonlinear Dynamics and Chaos//, 3rd ed., Sections 2.2–2.4 and 3.7. CRC Press.",
        ]
        body = txt("\n".join(refs), 10, at=(0.143, 0.24), w=0.80, ls=1.45)
        self.new_page("**References**", body, say="These are the references for today's session.")
