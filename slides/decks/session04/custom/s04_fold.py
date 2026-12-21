import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent))
from s04_common import *


class S04Fold(Lecture):
    first_page = 4

    def build(self):
        g, curve, zero = fold_graph()
        mu = MathTex(r"\dot x = \mu + x^2", font_size=50, color=C_INK).move_to([X(0.47), Y(0.73), 0])
        self.new_page("The **fold** in one picture", g, curve, zero, mu, say="""
            The saddle-node normal form is x dot equals mu plus x squared. Its equilibria are where the parabola
            meets zero. The parameter moves the parabola vertically.
        """)
        states = [card((0.70, 0.20, 0.23, 0.15), "MU < 0", "two fixed points", C_MOSS, C_PALE),
                  card((0.70, 0.39, 0.23, 0.15), "MU = 0", "one half-stable point", C_EMBER, C_PEACH),
                  card((0.70, 0.58, 0.23, 0.15), "MU > 0", "no fixed points", C_ELECTRIC, C_ICE)]
        self.reveal(*states)
        eq = tex(r"f(x^*;\mu_c)=0\qquad f_x(x^*;\mu_c)=0", size=42).move_to([X(0.52), Y(0.36), 0])
        self.new_page("A bifurcation is a **loss of hyperbolicity**", eq, txt("The equilibrium exists, but its restoring slope has become zero.", 17, at=(0.20, 0.48), w=0.58, color=C_SLATE),
                      say="""
            Away from a bifurcation, the implicit function theorem lets equilibria move smoothly with the parameter.
            So something qualitative can change only when the slope f sub x vanishes.
        """)
        cond = tex(r"a=f_\mu\neq0\qquad b=\tfrac12 f_{xx}\neq0", size=42).move_to([X(0.52), Y(0.35), 0])
        local = tex(r"\dot x=a(\mu-\mu_c)+b(x-x^*)^2", size=44).move_to([X(0.52), Y(0.52), 0])
        self.new_page("The saddle-node **theorem**", cond, local, txt("near the collision: one stable + one unstable → none", 16, at=(0.20, 0.61), w=0.62, color=C_OCEAN),
                      say="""
            The theorem says that a generic smooth system looks like this near the collision. The two derivatives
            are the non-degeneracy conditions: parameter change moves the graph, and the tangency is genuinely quadratic.
        """)
        csd = tex(r"|\lambda|\approx2\sqrt{|ab|\,|\mu-\mu_c|}", size=46).move_to([X(0.52), Y(0.36), 0])
        time = tex(r"\tau_{\rm recovery}=1/|\lambda|", size=42).move_to([X(0.52), Y(0.52), 0])
        self.new_page("Approaching the fold: **slower recovery**", csd, time, txt("critical slowing down", 18, at=(0.20, 0.63), w=0.50, color=C_EMBER, weight=W_BOLD),
                      say="""
            The eigenvalue approaches zero as the fold approaches. Recovery time diverges like the inverse square
            root of the distance to the fold. A system can therefore lose resilience before it visibly jumps.
        """)
