"""Session 3, part A: lab cover, goals and setup check."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent))
from s03_common import *  # noqa: E402,F403


class S03Intro(Lecture):
    first_page = 1
    layout_name = "cover"

    def build(self):
        kicker = txt("BACHELOR IN APPLIED MATHEMATICS  ·  2026–27", 12, at=(0.47, 0.25), color=C_MOSS, weight=W_BOLD)
        ttl = para("MATHEMATICAL\n**MODELING**", 40, w=SW(0.46), color=C_INK, weight=W_LIGHT, bweight=W_BOLD,
                   bcolor=C_OCEAN, ls=0.9, at=(0.47, 0.31))
        sub = txt("Session 3 · Laboratory: numerical tools for one-dimensional models", 17, at=(0.47, 0.585), w=0.46)
        who = txt("David Gómez-Ullate  ·  Daniel Precioso", 12, at=(0.47, 0.75), color=C_SLATE)
        self.new_page(False, kicker, ttl, sub, who, layout="cover", number=False, say="""
            Welcome to the first lab. Last session we analysed the budworm model with pencil and paper. Today we
            put it on the computer, and we learn how far we can trust what the computer tells us.
        """)

        # Goals replace the artificial timetable. The tasks are paced by student work.
        goals = [
            ("INTEGRATE", "solve a scalar IVP\nwith solve_ivp", C_ELECTRIC, C_ICE),
            ("VERIFY", "compare Euler and RK4\nwith a known answer", C_EMBER, C_PEACH),
            ("IMPLEMENT", "turn the budworm\nmodel into code", C_MOSS, C_PALE),
            ("EXPERIMENT", "change parameters\nand interpret the result", C_OCEAN, C_SILVER),
        ]
        cards = []
        for k, (label, body, fg, bg) in enumerate(goals):
            fx = 0.143 + (k % 2) * 0.405
            fy = 0.28 + (k // 2) * 0.22
            cards.append(VGroup(panel((fx, fy, 0.36, 0.17), fill=bg),
                                box_label(f"**{label}**", (fx + 0.02, fy + 0.095, 0.15, 0.045), 11, color=fg),
                                txt(body, 13, at=(fx + 0.19, fy + 0.045), w=0.15)))
        core = txt("Each task ends with a **checkpoint**: reproduce a number before moving on.", 15,
                   at=(0.143, 0.70), w=0.80, color=C_MOSS)
        self.new_page("What you will **leave with**", *cards, core, say="""
            This is a working lab, not a race through a timetable. By the end, you should be able to integrate an
            initial-value problem, verify a solver, implement the budworm, and run experiments whose results you can explain.
        """)
        self.step(say="""
            Work through the tasks in order, but use your own pace. Each task ends with a checkpoint: reproduce a
            number before moving on. If your number is wrong, stop and find the bug rather than building on it.
        """)

        test = code_block(['python -c "import numpy, scipy, matplotlib, streamlit; print(\'ok\')"'], (0.143, 0.27), 0.80, pt=13)
        fix = txt("Prints **ok**? You are ready. An error? Sit with a neighbour; we fix it after class.", 14,
                  at=(0.143, 0.36), w=0.80, bcolor=C_OCEAN)
        steps = ["Prediction", "Implementation", "Verification", "Experiment", "Interpretation", "Limitations"]
        chips = []
        for k, label in enumerate(steps):
            fx = 0.143 + k * 0.135
            fg, bg = (C_EMBER, C_PEACH) if k in (0, 2) else (C_OCEAN, C_ICE)
            chips.append(VGroup(panel((fx, 0.50, 0.122, 0.08), fill=bg),
                                box_label(f"**{label}**", (fx, 0.50, 0.122, 0.08), 10.5, color=fg)))
        lab = txt("Every lab page follows the same six headings:", 13, at=(0.143, 0.455), color=C_SLATE)
        rule = panel((0.143, 0.66, 0.80, 0.09), fill=C_PEACH)
        rule_t = box_label("Write your **prediction** before you run anything. **Verify** before you trust anything.",
                           (0.143, 0.66, 0.80, 0.09), 14, weight=W_NORMAL, bweight=W_BOLD, bcolor=C_EMBER)
        self.new_page("Before you **start**", test, fix, say="""
            First, the setup check. Open a terminal in your environment and run this one line. If it prints ok,
            you are ready. If not, sit with a neighbour for today and we fix your installation after class.
        """)
        self.step(say="""
            Every lab page has the same six headings: prediction, implementation, verification, experiment,
            interpretation and limitations. Two of them matter most.
        """)
        self.reveal(lab, *chips, lag=0.1, rt=1.2)
        self.step(say="""
            Write your prediction down before you run the code; otherwise you cannot be surprised. And verify
            your code against something you know before you trust it on something you don't.
        """)
        self.reveal(VGroup(rule, rule_t))
