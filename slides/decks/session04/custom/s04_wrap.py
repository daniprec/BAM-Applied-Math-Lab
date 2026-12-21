import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent))
from s04_common import *


class S04Wrap(Lecture):
    first_page = 12

    def build(self):
        eq = tex(r"k(t)", r"=", r"k_0", r"+", r"\varepsilon t", size=48)
        flow = txt("slow forest growth  →  fold crossing  →  outbreak  →  forest loss  →  collapse", 17, at=(0.18, 0.46), w=0.70, color=C_OCEAN)
        self.new_page("A changing forest makes a **cycle**", eq, flow, say="""
            So far k was an external control. If the forest itself grows and is damaged by the outbreak, k becomes a
            slow variable. The hysteresis loop can then become a cycle of outbreaks.
        """)
        warn = [card((0.15, 0.28, 0.24, 0.24), "BASIN", "refuge basin\nshrinks", C_ELECTRIC, C_ICE),
                card((0.38, 0.28, 0.24, 0.24), "SLOPE", "|f'(x*)|\nshrinks", C_EMBER, C_PEACH),
                card((0.61, 0.28, 0.24, 0.24), "RECOVERY", "perturbations\nlast longer", C_MOSS, C_PALE)]
        self.new_page("Before the jump: **loss of resilience**", *warn, txt("What would you measure in data?", 16, at=(0.20, 0.66), w=0.55, color=C_SLATE),
                      say="""
            Three signals point in the same direction: the basin gets narrower, the restoring slope gets smaller,
            and recovery becomes slower. These are warnings, not predictions; the model tells us what to look for.
        """)
        q = panel((0.15, 0.25, 0.80, 0.20), fill=C_ICE)
        qt = txt("**EXIT QUESTION**", 11, at=(0.18, 0.28), color=C_ELECTRIC)
        qq = txt("At r = 0.56 and k = 9, name two ways an outbreak can begin.", 19, at=(0.18, 0.34), w=0.70)
        ans = txt("kick across the unstable threshold  ·  move parameters across the fold", 15, at=(0.18, 0.58), w=0.70, color=C_MOSS)
        self.new_page("Before you **leave**", q, qt, qq, ans, txt("Next: epidemics, thresholds, and final size.", 13, at=(0.18, 0.73), w=0.70, color=C_SLATE),
                      say="""
            Before you leave, answer this. At r equals 0.56 and k equals 9, an outbreak can begin from a kick in the
            population or from a parameter change that crosses the fold. Next time we use the same threshold logic for epidemics.
        """)
        refs = ["Strogatz (2024), Nonlinear Dynamics and Chaos, Sections 3.0–3.1, 3.6–3.7.",
                "Ludwig, Jones & Holling (1978), The spruce budworm problem.",
                "Scheffer et al. (2001), Catastrophic shifts in ecosystems.",
                "Scheffer et al. (2009), Early-warning signals for critical transitions."]
        self.new_page("**References**", txt("\n".join(refs), 12, at=(0.18, 0.28), w=0.72, ls=1.5), say="These are the references for today's lecture.")
