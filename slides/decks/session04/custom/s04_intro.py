import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent))
from s04_common import *


class S04Intro(Lecture):
    first_page = 1
    layout_name = "cover"

    def build(self):
        k, t, s, w = cover("", "Session 4 · The budworm outbreak: hysteresis")
        self.new_page(False, k, t, s, w, layout="cover", number=False, say="""
            Last session we put the budworm model on the computer. Today we change the parameters slowly and watch
            a small change in the forest produce a large, sudden outbreak.
        """)

        blocks = [("0–12", "The fold", C_ELECTRIC, C_ICE), ("12–30", "Budworm\nbifurcation", C_MOSS, C_PALE),
                  ("30–48", "Hysteresis\nloop", C_EMBER, C_PEACH), ("48–66", "Forest\nfeedback", C_OCEAN, C_SILVER),
                  ("66–80", "Questions\nand play", C_SLATE, C_SILVER)]
        cards = []
        for i, (tm, name, fg, bg) in enumerate(blocks):
            x = 0.14 + i * 0.17
            cards.append(VGroup(panel((x, 0.32, 0.15, 0.23), fill=bg), box_label("**" + tm + "**", (x, 0.34, 0.15, 0.05), 12, color=fg),
                                para(name, 13, w=SW(0.14), align="c", at=(x + 0.005, 0.43))))
        self.new_page("The **arc** of today's lecture", *cards, say="""
            We will move from the local mechanism, the saddle-node fold, to the global story: a hysteresis loop,
            a cusp in parameter space, and a forest that changes slowly enough to create repeated outbreaks.
        """)
        q = panel((0.16, 0.25, 0.78, 0.20), fill=C_ICE)
        qt = txt("**STARTING QUESTION**", 11, at=(0.19, 0.28), color=C_ELECTRIC)
        qq = txt("Why does returning the forest to its previous state not necessarily end the outbreak?", 19, at=(0.19, 0.34), w=0.72)
        self.new_page("A small change can make a **big jump**", q, qt, qq, say="""
            Keep this question in mind. The answer is not that the model is discontinuous. The equations remain smooth;
            the geometry of the equilibria creates the jump.
        """)
