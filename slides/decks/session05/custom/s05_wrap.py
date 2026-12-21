import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent))
from s05_common import *


class S05Wrap(Lecture):
    first_page = 14

    def build(self):
        cards = [card((0.15, 0.28, 0.24, 0.24), "INVASION", "R₀ > 1", C_ELECTRIC, C_ICE),
                 card((0.38, 0.28, 0.24, 0.24), "PEAK", "S = 1/R₀", C_EMBER, C_PEACH),
                 card((0.61, 0.28, 0.24, 0.24), "FINAL SIZE", "conserved\nquantity", C_MOSS, C_PALE)]
        self.new_page("Three questions, **three tools**", *cards, txt("model  →  threshold  →  consequence", 17, at=(0.20, 0.66), w=0.55, color=C_OCEAN),
                      say="""
            We now have three layers of understanding: the compartments build the model, R-zero gives the invasion
            threshold, and the first integral gives the final burden.
        """)
        q = panel((0.15, 0.25, 0.80, 0.20), fill=C_ICE)
        qt = txt("**EXIT QUESTION**", 11, at=(0.18, 0.28), color=C_ELECTRIC)
        qq = txt("A disease has β = 0.3 per day and an infectious period of 10 days. Compute R₀.", 18, at=(0.18, 0.34), w=0.70)
        ans = txt("γ = 0.1 per day   →   R₀ = β/γ = 3", 16, at=(0.18, 0.58), w=0.70, color=C_MOSS)
        self.new_page("Before you **leave**", q, qt, qq, ans, txt("Next: the laboratory—simulate SIR and SIS, then fit real data.", 13, at=(0.18, 0.73), w=0.70, color=C_SLATE),
                      say="""
            Before you leave, compute R-zero. A ten-day infectious period means gamma is one tenth per day, so the
            ratio is three. Next time is the lab: you will simulate these equations and compare the numerical output
            with today's thresholds and formulas.
        """)
        refs = ["Kermack & McKendrick (1927), A contribution to the mathematical theory of epidemics.",
                "Hethcote (2000), The mathematics of infectious diseases.",
                "Britton (2010), Stochastic epidemic models: a survey.",
                "Strogatz (2024), Nonlinear Dynamics and Chaos, epidemic model section."]
        self.new_page("**References**", txt("\n".join(refs), 12, at=(0.18, 0.28), w=0.72, ls=1.5), say="These are the references for today's lecture.")
