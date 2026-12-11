"""Session 3, part A: cover, plan of the lab and setup check (pages 1-3, about 8 minutes)."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent))
from s03_common import *  # noqa: E402,F403


class S03Intro(Lecture):
    first_page = 1
    layout_name = "cover"

    def build(self):
        # ---------------------------------------------------------------- 1. cover
        kicker = txt("BACHELOR IN APPLIED MATHEMATICS  ·  2026–27", 12, at=(0.47, 0.25), color=C_MOSS, weight=W_BOLD)
        ttl = para("MATHEMATICAL\n**MODELING**", 40, w=SW(0.46), color=C_INK, weight=W_LIGHT, bweight=W_BOLD,
                   bcolor=C_OCEAN, ls=0.9, at=(0.47, 0.31))
        sub = txt("Session 3 · Laboratory: numerical tools for one-dimensional models", 17, at=(0.47, 0.585), w=0.46)
        who = txt("David Gómez-Ullate  ·  Daniel Precioso", 12, at=(0.47, 0.75), color=C_SLATE)
        self.new_page(False, kicker, ttl, sub, who, layout="cover", number=False, say="""
            Welcome to the first lab. Last session we analysed the budworm model with pencil and paper. Today we
            put it on the computer, and we learn how far we can trust what the computer tells us.""")

        # ---------------------------------------------------------------- 2. plan
        blocks = [("0–8", "Setup\ncheck", C_SLATE, C_SILVER), ("8–22", "Solvers", C_OCEAN, C_ICE),
                  ("22–40", "Task 1\nmodel in code", C_MOSS, C_PALE), ("40–55", "Task 2\ntime series", C_MOSS, C_PALE),
                  ("55–72", "Task 3\nan app", C_MOSS, C_PALE), ("72–80", "Wrap-up", C_SLATE, C_SILVER)]
        cards = []
        for k, (tm, name, fg, bg) in enumerate(blocks):
            fx = 0.143 + k * 0.135
            c_ = panel((fx, 0.30, 0.122, 0.24), fill=bg)
            t_ = box_label(f"**{tm}**", (fx, 0.32, 0.122, 0.05), 13, color=fg)
            n_ = para(name, 13, w=SW(0.115), color=C_INK, align="c", at=(fx + 0.0035, 0.40))
            cards.append(VGroup(c_, t_, n_))
        mins = txt("minutes", 11, at=(0.143, 0.255), color=C_SLATE)
        core = txt("Tasks 1–3 are the **core** of the lab. Each one ends with a **checkpoint**: a number you must "
                   "reproduce before moving on.", 14, at=(0.143, 0.62), w=0.80, bcolor=C_MOSS)
        home = txt("At home: the ungraded practice app and the page on reproducible code.", 13, at=(0.143, 0.73),
                   color=C_SLATE)
        self.new_page("**Today** in the lab", mins, *cards, say="""
            Here is the plan for the eighty minutes. A quick setup check, a short summary of how numerical solvers
            work, and then three core tasks on the budworm.""")
        self.step(say="""
            Each task ends with a checkpoint: a number from last session that your code must reproduce. If it does
            not, stop and find the bug before going on. The practice app and the page on reproducible code are for
            home.""")
        self.reveal(core, home)

        # ---------------------------------------------------------------- 3. before you start
        test = code_block(['python -c "import numpy, scipy, matplotlib, streamlit; print(\'ok\')"'], (0.143, 0.27), 0.80, pt=13)
        fix = txt("Prints **ok**? You are ready.  An error? Sit with a neighbour now; we fix it after class.", 14,
                  at=(0.143, 0.36), w=0.80, bcolor=C_OCEAN)
        steps = ["Prediction", "Implementation", "Verification", "Experiment", "Interpretation", "Limitations"]
        chips = []
        for k, s_ in enumerate(steps):
            fx = 0.143 + k * 0.135
            fg, bg = (C_EMBER, C_PEACH) if k in (0, 2) else (C_OCEAN, C_ICE)
            chips.append(VGroup(panel((fx, 0.50, 0.122, 0.08), fill=bg),
                                box_label(f"**{s_}**", (fx, 0.50, 0.122, 0.08), 10.5, color=fg)))
        lab = txt("Every lab page follows the same six headings:", 13, at=(0.143, 0.455), color=C_SLATE)
        rule = panel((0.143, 0.66, 0.80, 0.09), fill=C_PEACH)
        rule_t = box_label("Write your **prediction** before you run anything. **Verify** before you trust anything.",
                           (0.143, 0.66, 0.80, 0.09), 14, weight=W_NORMAL, bweight=W_BOLD, bcolor=C_EMBER)
        self.new_page("Before you **start**", test, fix, say="""
            First, the setup check. Open a terminal in your environment and run this one line. If it prints ok,
            you are ready. If not, sit with a neighbour for today and we fix your installation after class.""")
        self.step(say="""
            Every lab page has the same six headings: prediction, implementation, verification, experiment,
            interpretation and limitations. Two of them matter most.""")
        self.reveal(lab, *chips, lag=0.1, rt=1.2)
        self.step(say="""
            Write your prediction down before you run the code; otherwise you cannot be surprised. And verify
            your code against something you know before you trust it on something you don't.""")
        self.reveal(VGroup(rule, rule_t))
