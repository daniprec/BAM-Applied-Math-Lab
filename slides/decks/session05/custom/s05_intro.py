import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent))
from s05_common import *


class S05Intro(Lecture):
    first_page = 1
    layout_name = "cover"

    def build(self):
        k, t, s, w = cover("Session 5 · Epidemics: SIR and SIS")
        self.new_page(False, k, t, s, w, layout="cover", number=False, say="""
            Today we build the simplest epidemic models. The goal is not to predict one disease perfectly. It is to
            understand the threshold that decides whether an infection invades, peaks, and disappears.
        """)
        blocks = [("0–15", "Compartments", C_ELECTRIC, C_ICE), ("15–30", "SIR", C_MOSS, C_PALE),
                  ("30–48", "R-zero", C_EMBER, C_PEACH), ("48–66", "Peak and\nfinal size", C_OCEAN, C_SILVER),
                  ("66–80", "Questions\nand lab", C_SLATE, C_SILVER)]
        cards = []
        for i, (tm, name, fg, bg) in enumerate(blocks):
            x = 0.14 + i * 0.17
            cards.append(VGroup(panel((x, 0.32, 0.15, 0.23), fill=bg), box_label("**" + tm + "**", (x, 0.34, 0.15, 0.05), 12, color=fg),
                                para(name, 13, w=SW(0.14), align="c", at=(x + 0.005, 0.43))))
        self.new_page("The **arc** of today's lecture", *cards, say="""
            We will build the compartments, derive the SIR equations, find the threshold R-zero, and then use a
            conserved quantity to calculate the final size without integrating the time course.
        """)
        q = panel((0.16, 0.25, 0.78, 0.20), fill=C_ICE)
        qt = txt("**STARTING QUESTION**", 11, at=(0.19, 0.28), color=C_ELECTRIC)
        qq = txt("What single number tells us whether an infection can invade?", 21, at=(0.19, 0.34), w=0.70)
        self.new_page("From a story to a **threshold**", q, qt, qq, say="""
            The answer is a dimensionless ratio: how many new infections one typical infective creates in a fully
            susceptible population. We will derive it rather than treat it as a magic number.
        """)
