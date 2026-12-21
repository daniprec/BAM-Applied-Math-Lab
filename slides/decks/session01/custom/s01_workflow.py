"""Session 1, part C: the modelling workflow, exercise, exit question and references (pages 25-28)."""
from course.lecture import *


class Workflow(Lecture):
    first_page = 25

    def build(self):
        # ---------------------------------------------------------------- 25. the workflow
        stages = [("Formulate", "question, variables,\none term per process"), ("Nondimensionalize", "fewest parameter\ngroups"),
                  ("Analyse", "equilibria, stability,\nbifurcations"), ("Simulate", "what analysis\ncannot give"),
                  ("Validate", "data and known\nlimiting cases"), ("Criticize", "which assumption\nwould change it?")]
        cx, cy, rx, ry = X(0.55), Y(0.55), 4.1, 2.0
        angles = [PI / 2 - k * TAU / 6 for k in range(6)]
        pos = [np.array([cx + rx * np.cos(a), cy + ry * np.sin(a), 0]) for a in angles]
        nodes = []
        for k, ((head, line), p) in enumerate(zip(stages, pos)):
            fg, bg = HL[k % 3]
            box = RoundedRectangle(corner_radius=0.18, width=2.7, height=1.15, fill_color=bg, fill_opacity=1, stroke_width=0).move_to(p)
            h = T(head, 14, fg, W_BOLD).move_to(p + UP * 0.22)
            l = para(line, 10, w=2.5, color=C_INK, align="c")
            l.move_to(p + DOWN * 0.24)
            nodes.append(VGroup(box, h, l))
        arrows = []
        for k in range(6):
            a, b = angles[k], angles[(k + 1) % 6]
            pa = np.array([cx + rx * np.cos(a - 0.33), cy + ry * np.sin(a - 0.33), 0])
            pb = np.array([cx + rx * np.cos(b + 0.33), cy + ry * np.sin(b + 0.33), 0])
            arrows.append(CurvedArrow(pa, pb, angle=-0.35, color=C_GREEN, stroke_width=4, tip_length=0.18))
        centre = para("Go round\nmore than once", 13, w=3.0, color=C_SLATE, align="c").move_to([cx, cy, 0])
        self.new_page("The modelling **workflow**", say="""
            Every model in this course goes through the same stages. We formulate it: state the question, choose
            the variables, and write one term for each process. We nondimensionalize, to reduce the number of
            parameters. We analyse it, often answering the question without any simulation. We simulate what the
            analysis cannot give us. We validate against data and known cases. And we criticize it.""")
        self.reveal(*nodes, lag=0.12, rt=1.4)
        self.play(LaggedStart(*[Create(a) for a in arrows], lag_ratio=0.2), run_time=1.6)
        self.live += arrows
        self.step(say="""
            It is a loop, not a line. Criticism usually sends you back to the start with a better question.
            In the labs, from session three, you will follow a version of this loop every time.""")
        self.reveal(centre)

        # ---------------------------------------------------------------- 26. exercise
        eq = tex(r"\frac{dN}{dt} = rN\Big(1-\frac{N}{K}\Big)", size=56).move_to([X(0.33), Y(0.33), 0])
        task = txt("The logistic model makes assumptions about a real population.\n\n"
                   "**1.** Write down three of them.\n**2.** For each one, describe a situation where it fails.", 15,
                   at=(0.143, 0.45), w=0.5, ls=1.15)
        clock = VGroup(Circle(radius=1.05, stroke_color=C_GREEN, stroke_width=8, fill_color=C_PALE, fill_opacity=1),
                       T("6", 54, C_OCEAN, W_BOLD).shift(UP * 0.12), T("minutes", 12, C_SLATE).shift(DOWN * 0.5))
        clock.move_to([X(0.78), Y(0.40), 0])
        pairs = box_label("**In pairs**", (0.68, 0.58, 0.2, 0.06), 15, color=C_INK)
        sol = txt("Solutions on the course website, after class.", 11, at=(0.143, 0.80), color=C_SLATE)
        self.new_page("Your **turn**", eq, task, clock, pairs, sol, say="""
            Your turn. Work in pairs for six minutes. The logistic model makes assumptions about a real
            population. Write down three of them, and for each one describe a situation where it fails.
            For example: is the growth rate really constant?""")

        # ---------------------------------------------------------------- 27. before you leave
        q_card = panel((0.143, 0.24, 0.80, 0.2), fill=C_ICE)
        q_head = txt("**EXIT QUESTION**", 11, at=(0.165, 0.265), color=C_ELECTRIC)
        q = txt("Give one reason why a model that fits the data perfectly might still be a bad model.", 17,
                at=(0.165, 0.315), w=0.75)
        nxt = txt("**Next session:** a first real model, the spruce budworm", 15, at=(0.143, 0.53))
        read = txt("**Reading:** Strogatz, //Nonlinear Dynamics and Chaos//, Chapter 1  ·  Box (1976), //Science and statistics//", 13,
                   at=(0.143, 0.60), w=0.8)
        web = txt("Notes and exercises for this session: **What Is a Mathematical Model?** on the course website", 12,
                  at=(0.143, 0.70), w=0.8, color=C_SLATE, bcolor=C_OCEAN)
        self.new_page("Before you **leave**", q_card, q_head, q, nxt, read, web, say="""
            Before you leave, one question to answer in a sentence: give one reason why a model that fits the data
            perfectly might still be a bad model. Next session we build our first real model, the spruce budworm.
            For reading, chapter one of Strogatz, and George Box's short essay on science and statistics.
            Thank you, and see you next time.""")

        # ---------------------------------------------------------------- 28. references
        refs = [
            "Box, G. E. P. (1976). Science and statistics. //Journal of the American Statistical Association//, 71, 791–799.",
            "Box, G. E. P. (1979). Robustness in the strategy of scientific model building. In //Robustness in Statistics//, 201–236.",
            "Dyson, F. (2004). A meeting with Enrico Fermi. //Nature//, 427, 297.",
            "Epstein, J. M. (2008). Why model? //Journal of Artificial Societies and Social Simulation//, 11(4), 12.",
            "Kermack, W. O. and McKendrick, A. G. (1927). A contribution to the mathematical theory of epidemics. //Proc. R. Soc. A//, 115, 700–721.",
            "Levins, R. (1966). The strategy of model building in population biology. //American Scientist//, 54, 421–431.",
            "Lorenz, E. N. (1963). Deterministic nonperiodic flow. //Journal of the Atmospheric Sciences//, 20, 130–141.",
            "Ludwig, D., Jones, D. D. and Holling, C. S. (1978). Qualitative analysis of insect outbreak systems. //J. Animal Ecology//, 47, 315–332.",
            "Strogatz, S. H. (2024). //Nonlinear Dynamics and Chaos//, 3rd ed. CRC Press.",
        ]
        body = txt("\n".join(refs), 10, at=(0.143, 0.24), w=0.80, ls=1.45)
        self.new_page("**References**", body, say="These are the references for today's session.")
