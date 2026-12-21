import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent))
from s04_common import *


class S04Loop(Lecture):
    first_page = 8

    def build(self):
        g, lower, upper, unstable, f1, f2 = budworm_diagram()
        self.new_page("The budworm **bifurcation diagram**", g, lower, upper, unstable, f1, f2,
                      txt("stable", 12, at=(0.73, 0.34), color=C_MOSS), txt("unstable", 12, at=(0.73, 0.40), color=C_EMBER),
                      say="""
            Fix r at 0.56 and vary the carrying capacity k. The lower and upper branches are stable; the middle
            branch is unstable. The two folds are near k equals 9.93 and k equals 6.45.
        """)
        self.step(say="""
            This is not a time series. It is the family of equilibria. Each point says where the population would
            settle if k were held fixed at that value.
        """)
        loop = VGroup(Line(g.ax.c2p(5.2, 1.0), g.ax.c2p(9.93, 1.2), color=C_ELECTRIC, stroke_width=5),
                      CurvedArrow(g.ax.c2p(9.93, 1.2), g.ax.c2p(7.0, 7.1), angle=-1.2, color=C_ELECTRIC, stroke_width=5, tip_length=0.18),
                      Line(g.ax.c2p(7.0, 7.1), g.ax.c2p(6.45, 7.0), color=C_EMBER, stroke_width=5),
                      CurvedArrow(g.ax.c2p(6.45, 7.0), g.ax.c2p(5.2, 1.0), angle=-1.0, color=C_EMBER, stroke_width=5, tip_length=0.18))
        self.new_page("Increase k, then **decrease k**", g, lower, upper, unstable, f1, f2, loop,
                      txt("up", 13, at=(0.38, 0.67), color=C_ELECTRIC, weight=W_BOLD), txt("down", 13, at=(0.56, 0.67), color=C_EMBER, weight=W_BOLD),
                      say="""
            Increase k: the refuge branch ends at the upper fold and the state jumps to the outbreak branch. Decrease
            k: the outbreak persists until the lower fold. The path up and the path down are different.
        """)
        eq = tex(r"k(x)=\frac{2x^3}{x^2-1}\qquad r(x)=\frac{2x^2}{(x^2-1)^2}", size=38).move_to([X(0.52), Y(0.35), 0])
        cusp = tex(r"(k_c,r_c)=(3\sqrt3,\,3\sqrt3/8)\approx(5.20,0.65)", size=38).move_to([X(0.52), Y(0.51), 0])
        self.new_page("The folds meet at a **cusp**", eq, cusp, txt("inside: three fixed points  ·  outside: one", 16, at=(0.20, 0.65), w=0.65, color=C_OCEAN),
                      say="""
            The saddle-node curves can be parametrized by the double root x. They meet at x equals square root of 3,
            producing a cusp. Inside the cusp there are three equilibria; outside there is only one.
        """)
        cards = [card((0.15, 0.27, 0.24, 0.25), "TRIGGER", "k crosses 9.93\nrefuge disappears", C_EMBER, C_PEACH),
                 card((0.38, 0.27, 0.24, 0.25), "MEMORY", "state depends\non the path", C_ELECTRIC, C_ICE),
                 card((0.61, 0.27, 0.24, 0.25), "RELEASE", "k crosses 6.45\noutbreak collapses", C_MOSS, C_PALE)]
        self.new_page("Hysteresis is **memory in a deterministic model**", *cards, say="""
            Nothing random is required. The model remembers its history because two attractors coexist over an interval.
            An outbreak starts at one threshold and ends at another.
        """)
