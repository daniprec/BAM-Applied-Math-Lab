import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent))
from s05_common import *


class S05Model(Lecture):
    first_page = 4

    def build(self):
        flow = VGroup(panel((0.16, 0.36, 0.19, 0.10), fill=C_ICE), box_label("SUSCEPTIBLE", (0.16, 0.36, 0.19, 0.10), 12, color=C_ELECTRIC),
                      panel((0.41, 0.36, 0.19, 0.10), fill=C_PEACH), box_label("INFECTIOUS", (0.41, 0.36, 0.19, 0.10), 12, color=C_EMBER),
                      panel((0.66, 0.36, 0.19, 0.10), fill=C_PALE), box_label("REMOVED", (0.66, 0.36, 0.19, 0.10), 12, color=C_MOSS),
                      Arrow([X(0.35), Y(0.41), 0], [X(0.40), Y(0.41), 0], buff=0.05, color=C_SLATE),
                      Arrow([X(0.60), Y(0.41), 0], [X(0.65), Y(0.41), 0], buff=0.05, color=C_SLATE))
        self.new_page("Three **compartments**", flow, txt("people move one way: S → I → R", 18, at=(0.25, 0.60), w=0.50, color=C_OCEAN),
                      say="""
            We group people by state rather than follow individuals. Susceptible people can become infectious, and
            infectious people leave the infectious class into a removed class.
        """)
        eq = tex(r"\dot S", r"=", r"-\beta SI", r"\qquad", r"\dot I", r"=", r"\beta SI-\gamma I", r"\qquad", r"\dot R", r"=", r"\gamma I", size=42)
        self.new_page("The **SIR** model", eq, txt("S + I + R = 1", 22, at=(0.20, 0.55), w=0.30, color=C_OCEAN),
                      say="""
            Using fractions of the population, the SIR model has two rates. Beta creates new infections through
            contact, and gamma removes infectious people. The fractions always sum to one.
        """)
        eq2 = tex(r"\dot S=-R_0SI\qquad\dot I=(R_0S-1)I", size=40).move_to([X(0.52), Y(0.36), 0])
        tau = tex(r"\tau=\gamma t\qquad R_0=\frac{\beta}{\gamma}", size=38).move_to([X(0.52), Y(0.53), 0])
        self.new_page("Nondimensionalization leaves **one number**", eq2, tau, txt("transmission ÷ recovery", 16, at=(0.20, 0.65), w=0.45, color=C_SLATE),
                      say="""
            Measure time in infectious periods. Then beta and gamma collapse into their ratio, R-zero. This is the
            same modelling move we used for the budworm: remove units to reveal the controlling parameters.
        """)
        g, ss, ii, rr = sir_curves()
        labels = [txt("S", 14, at=(0.73, 0.34), color=C_ELECTRIC), txt("I", 14, at=(0.73, 0.41), color=C_EMBER), txt("R", 14, at=(0.73, 0.48), color=C_MOSS)]
        self.new_page("One epidemic, three **trajectories**", g, ss, ii, rr, *labels, say="""
            A typical SIR trajectory has one irreversible motion: S falls, R rises, and I makes a pulse. The pulse is
            what we call the epidemic, but the threshold is hidden in the equation for I.
        """)
        sis = tex(r"\dot I", r"=", r"(\beta-\gamma)I", r"-", r"\beta I^2", size=48)
        cap = tex(r"I^*", r"=", r"1-\frac1{R_0}", size=46)
        self.new_page("SIS returns to a **logistic equation**", sis, cap, txt("no immunity → endemic equilibrium", 16, at=(0.20, 0.65), w=0.55, color=C_OCEAN),
                      say="""
            If recovery gives no immunity, people return to S. Because S plus I equals one, SIS reduces to the logistic
            equation. Below threshold infection dies out; above threshold it settles at an endemic level.
        """)
