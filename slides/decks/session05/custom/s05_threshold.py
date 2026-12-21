import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent))
from s05_common import *


class S05Threshold(Lecture):
    first_page = 9

    def build(self):
        eq = tex(r"\dot I", r"=", r"(\beta S-\gamma)I", r"=", r"\gamma(R_0S-1)I", size=50)
        self.new_page("The invasion **test**", eq, txt("early infection: S ≈ 1", 18, at=(0.20, 0.53), w=0.40, color=C_SLATE),
                      say="""
            At the start, almost everybody is susceptible. The sign of I dot is therefore the sign of beta minus
            gamma, or equivalently R-zero minus one.
        """)
        theorem = VGroup(card((0.16, 0.29, 0.24, 0.24), "R₀ < 1", "infection\ndies out", C_MOSS, C_PALE),
                         card((0.38, 0.29, 0.24, 0.24), "R₀ = 1", "critical\nthreshold", C_EMBER, C_PEACH),
                         card((0.60, 0.29, 0.24, 0.24), "R₀ > 1", "epidemic\ncan grow", C_ELECTRIC, C_ICE))
        self.new_page("Threshold **theorem**", theorem, txt("invasion is a local question", 16, at=(0.20, 0.65), w=0.55, color=C_OCEAN),
                      say="""
            This is the threshold theorem. It is local: it tells us whether a small introduction grows. It does not
            yet tell us how large the epidemic will become.
        """)
        peak = tex(r"\dot I=0\quad\Longleftrightarrow\quad S=\frac1{R_0}", size=42).move_to([X(0.52), Y(0.42), 0])
        pc = tex(r"p_c", r"=", r"1-\frac1{R_0}", size=48)
        self.new_page("The peak occurs at the **threshold**", peak, pc, txt("not when everyone is safe", 16, at=(0.20, 0.66), w=0.45, color=C_EMBER),
                      say="""
            The infectious fraction peaks when the susceptible fraction falls to one over R-zero. That is exactly the
            herd-immunity threshold. But the epidemic does not stop at the peak.
        """)
        first = tex(r"\frac{dS}{dR}=-R_0S\quad\Longrightarrow\quad S=S_0e^{-R_0(R-R_0^{\rm init})}", size=34).move_to([X(0.52), Y(0.34), 0])
        integral = tex(r"I+S-\frac1{R_0}\ln S=\text{constant}", size=40).move_to([X(0.52), Y(0.53), 0])
        self.new_page("Remove **time** from the problem", first, integral, say="""
            Divide one differential equation by another. Time disappears, and the trajectory in the S-I plane lies on
            a level set. This conserved quantity is the key to the final size.
        """)
        final = tex(r"\ln\frac{S_0}{S_\infty}", r"=", r"R_0(1-S_\infty)", size=52)
        overshoot = txt("final infected fraction  >  herd-immunity threshold", 18, at=(0.20, 0.61), w=0.65, color=C_OCEAN, weight=W_BOLD)
        self.new_page("The **final-size relation**", final, overshoot, say="""
            The final susceptible fraction is the unique root of this equation. The outbreak overshoots herd immunity:
            infections continue while the infectious class drains.
        """)
        z = tex(r"z", r"=", r"1-e^{-R_0z}", size=52)
        ex = card((0.58, 0.32, 0.28, 0.22), "R₀ = 3", "herd threshold: 0.67\nfinal size: about 0.94", C_EMBER, C_PEACH)
        self.new_page("A number worth **remembering**", z, ex, txt("The threshold predicts invasion. The conserved quantity predicts burden.", 15, at=(0.20, 0.68), w=0.70, color=C_SLATE),
                      say="""
            With a small initial seed, z equals one minus exp of minus R-zero z. For R-zero equals three, herd immunity
            begins at 67 percent, but the unmitigated final size is about 94 percent.
        """)
