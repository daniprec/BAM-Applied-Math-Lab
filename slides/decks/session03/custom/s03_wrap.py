"""Session 3, part D: extensions, exit question and references (pages 12-14, about 8 minutes)."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent))
from s03_common import *  # noqa: E402,F403


class S03Wrap(Lecture):
    first_page = 12

    def build(self):
        # ---------------------------------------------------------------- 12. finished early / at home
        early = [checkpoint((0.143, 0.25, 0.255, 0.28), "MICHAELIS–MENTEN",
                            "An enzyme uses up its substrate. Verify the solver against the implicit exact solution.",
                            C_OCEAN, C_ICE),
                 checkpoint((0.415, 0.25, 0.255, 0.28), "HEUN'S METHOD",
                            "Code the improved Euler method. Predict the error ratio when h is halved, then measure it.",
                            C_OCEAN, C_ICE),
                 checkpoint((0.687, 0.25, 0.255, 0.28), "EULER WITH h = 5",
                            "On the decay problem the exact solution decays. What does Euler do, and why?",
                            C_OCEAN, C_ICE)]
        home = [checkpoint((0.143, 0.60, 0.39, 0.18), "AT HOME  ·  PRACTICE",
                           "Practice: Budworm App. Ungraded, with a self-check.", C_MOSS, C_PALE),
                checkpoint((0.55, 0.60, 0.39, 0.18), "AT HOME  ·  READ",
                           "Reproducible Code: environments, seeds, versions.", C_MOSS, C_PALE)]
        self.new_page("Finished **early**?", *early, say="""
            If you finish the three tasks early, pick one of these. The Michaelis-Menten page verifies the solver
            on an enzyme model with an implicit exact solution. Or code Heun's method and predict its error ratio.
            Or run Euler with a step of five on the decay problem and explain what goes wrong.""")
        self.step(say="""
            At home: the practice app, which is not graded, and the short page on reproducible code.""")
        self.reveal(*home)

        # ---------------------------------------------------------------- 13. before you leave
        q_card = panel((0.143, 0.24, 0.80, 0.2), fill=C_ICE)
        q_head = txt("**EXIT QUESTION**", 11, at=(0.165, 0.265), color=C_ELECTRIC)
        q = txt("You halve the step of your Euler code and the error at t = 10 falls by a factor of 16, not 2. "
                "What is the most likely explanation?", 16, at=(0.165, 0.315), w=0.75)
        nxt = txt("**Next session:** the budworm outbreak. Saddle-node bifurcations, hysteresis, and a forest that moves.",
                  14, at=(0.143, 0.52), w=0.80)
        read = txt("**Reading:** Strogatz, //Nonlinear Dynamics and Chaos//, Section 2.8 (today), Sections 3.0–3.1, "
                   "3.6 and 3.7 (next session)", 13, at=(0.143, 0.62), w=0.8)
        web = txt("Lab pages: **Solving Initial Value Problems** and the three **Budworm** pages on the course website",
                  12, at=(0.143, 0.73), w=0.8, color=C_SLATE, bcolor=C_OCEAN)
        self.new_page("Before you **leave**", q_card, q_head, q, nxt, read, web, say="""
            Before you leave: you halve the step of your Euler code and the error falls by a factor of sixteen
            instead of two. What is the most likely explanation? Next session we explain what you saw in the app:
            saddle-node bifurcations and hysteresis. Read section two point eight of Strogatz for today, and
            sections three point zero, three point one, three point six and three point seven for next time.""")

        # ---------------------------------------------------------------- 14. references
        refs = [
            "Dormand, J. R. and Prince, P. J. (1980). A family of embedded Runge–Kutta formulae. //J. Comput. Appl. Math.//, 6, 19–26.",
            "Hairer, E., Nørsett, S. P. and Wanner, G. (1993). //Solving Ordinary Differential Equations I//, 2nd ed., Chapter II. Springer.",
            "Harris, C. R. et al. (2020). Array programming with NumPy. //Nature//, 585, 357–362.",
            "Hunter, J. D. (2007). Matplotlib: a 2D graphics environment. //Computing in Science & Engineering//, 9, 90–95.",
            "Sandve, G. K. et al. (2013). Ten simple rules for reproducible computational research. //PLoS Comput. Biol.//, 9, e1003285.",
            "Strogatz, S. H. (2024). //Nonlinear Dynamics and Chaos//, 3rd ed., Section 2.8. CRC Press.",
            "Virtanen, P. et al. (2020). SciPy 1.0: fundamental algorithms for scientific computing in Python. //Nature Methods//, 17, 261–272.",
        ]
        body = txt("\n".join(refs), 10, at=(0.143, 0.24), w=0.80, ls=1.45)
        self.new_page("**References**", body, say="These are the references for today's lab.")
