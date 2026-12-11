"""Session 1, part A: introduction to the course (pages 1-11, about 30 minutes)."""
from course.lecture import *


def initials(s, cx, cy, r=0.42, fill=None):
    c = Circle(radius=r, fill_color=fill or C_OCEAN, fill_opacity=1, stroke_width=0).move_to([cx, cy, 0])
    return VGroup(c, T(s, 15, WHITE, W_BOLD).move_to(c))


def icon_ring(cx, cy, r=0.55, color=None):
    return Circle(radius=r, stroke_color=color or C_GREEN, stroke_width=5, fill_color=WHITE, fill_opacity=1).move_to([cx, cy, 0])


def icon_phone(cx, cy):
    body = RoundedRectangle(corner_radius=0.06, width=0.36, height=0.6, stroke_color=C_INK, stroke_width=4).move_to([cx, cy, 0])
    dot = Dot([cx, cy - 0.22, 0], radius=0.03, color=C_INK)
    slash = Line([cx - 0.33, cy - 0.33, 0], [cx + 0.33, cy + 0.33, 0], color=C_EMBER, stroke_width=7)
    return VGroup(body, dot, slash)


def icon_clock(cx, cy):
    face = Circle(radius=0.3, stroke_color=C_INK, stroke_width=4).move_to([cx, cy, 0])
    h1 = Line([cx, cy, 0], [cx, cy + 0.2, 0], color=C_INK, stroke_width=4)
    h2 = Line([cx, cy, 0], [cx + 0.15, cy - 0.05, 0], color=C_INK, stroke_width=4)
    return VGroup(face, h1, h2)


def icon_people(cx, cy):
    g = VGroup()
    for dx in (-0.16, 0.16):
        g.add(Circle(radius=0.09, stroke_color=C_INK, stroke_width=4).move_to([cx + dx, cy + 0.12, 0]))
        g.add(Arc(radius=0.17, start_angle=0, angle=PI, stroke_color=C_INK, stroke_width=4).move_to([cx + dx, cy - 0.12, 0]))
    return g


def check(cx, cy, color, s=0.18):
    return VMobject(stroke_color=color, stroke_width=7).set_points_as_corners(
        [[cx - s, cy, 0], [cx - s / 3, cy - s * 0.7, 0], [cx + s, cy + s * 0.8, 0]])


def cross(cx, cy, color, s=0.15):
    return VGroup(Line([cx - s, cy - s, 0], [cx + s, cy + s, 0], color=color, stroke_width=7),
                  Line([cx - s, cy + s, 0], [cx + s, cy - s, 0], color=color, stroke_width=7))


class Intro(Lecture):
    first_page = 1
    layout_name = "cover"

    def build(self):
        # ---------------------------------------------------------------- 1. cover
        kicker = txt("BACHELOR IN APPLIED MATHEMATICS  ·  2026–27", 10, at=(0.47, 0.25), color=C_MOSS, weight=W_BOLD)
        ttl = para("MATHEMATICAL\n**MODELING**", 40, w=SW(0.46), color=C_INK, weight=W_LIGHT, bweight=W_BOLD,
                   bcolor=C_OCEAN, ls=0.9, at=(0.47, 0.31))
        sub = txt("Session 1 · What is mathematical modeling?", 17, at=(0.47, 0.585), w=0.46)
        who = txt("David Gómez-Ullate  ·  Daniel Precioso", 12, at=(0.47, 0.72), color=C_SLATE)
        self.new_page(False, kicker, ttl, sub, who, layout="cover", number=False, say="""
            Welcome to Mathematical Modeling. This is the first session of forty. We will spend the first half
            of today on how the course works, and the second half on the question in the title:
            what is a mathematical model, and when is one any good?""")

        # ---------------------------------------------------------------- 2. who we are
        def person(fx, photo, name, title, role, office):
            card_ = panel((fx, 0.24, 0.37, 0.44))
            face = photo_circle(photo, (fx + 0.025, 0.29, 0.095, 0.095 * 16 / 9), ring=C_GREEN, lw=3)
            nm = txt(f"**{name}**", 15, at=(fx + 0.14, 0.31), w=0.225, color=C_OCEAN)
            tl = txt(title, 12, at=(fx + 0.14, 0.37), w=0.225, color=C_SLATE)
            rl = txt(role, 13, at=(fx + 0.03, 0.52), w=0.32, color=C_INK)
            of = txt(f"Office **{office}** (Madrid)", 12, at=(fx + 0.03, 0.59), w=0.32, color=C_SLATE)
            return Group(card_, face, nm, tl, rl, of)
        a = person(0.143, "people/gomez_ullate.png", "David Gómez-Ullate", "Professor of Applied Mathematics",
                   "Teaches the **theory** sessions", "T-03.05")
        b = person(0.56, "people/precioso.png", "Daniel Precioso", "Post Doc",
                   "Teaches the **application** sessions", "T-05.20")
        foot = txt("Office hours on request: write to either of us by email.", 12, at=(0.143, 0.73), color=C_SLATE)
        self.new_page("Who **we** are", a, b, foot, say="""
            Two of us teach this course. David Gomez-Ullate is Professor of Applied Mathematics, and he leads the
            theory sessions. Daniel Precioso is a postdoctoral researcher, and he leads the application sessions,
            where we build and simulate the models in Python. David's office is T 3 0 5 and Daniel's is T 5 20, both
            in the Madrid tower. Office hours are on request: just write to either of us.""")

        # ---------------------------------------------------------------- 3. classroom rules
        cols = []
        for k, (ico, head, line) in enumerate([
                (icon_phone, "Phones away", "No phones or headphones during class."),
                (icon_clock, "On time", "Arrive before the session starts."),
                (icon_people, "Respect", "Keep the room a good place to learn and to ask questions.")]):
            fx = 0.143 + k * 0.275
            cx, cy = X(fx + 0.115), Y(0.36)
            ring = icon_ring(cx, cy); ic = ico(cx, cy)
            h = box_label(f"**{head}**", (fx, 0.47, 0.23, 0.06), 16, color=C_INK)
            t = para(line, 12, w=SW(0.23), color=C_INK, align="c", at=(fx, 0.55))
            cols.append(VGroup(ring, ic, h, t))
        note = txt("If a rule is broken you may be asked to leave, and the session counts as an absence.", 11,
                   at=(0.143, 0.8), color=C_SLATE)
        self.new_page("Classroom **rules**", *cols, note, say="""
            Three classroom rules. Phones and headphones stay away during class. Please be on time. And keep the
            room a place where anyone can ask a question without feeling silly. If a rule is broken, you may be
            asked to leave, and that session counts as an absence.""")

        # ---------------------------------------------------------------- 4. what we model
        systems = [("Forests", "s. 2"), ("Epidemics", "s. 5"), ("Chemical clocks", "s. 7"), ("Neurons", "s. 9"),
                   ("Fireflies", "s. 10"), ("Flocks", "s. 13"), ("Markets", "s. 17"), ("Animal coats", "s. 20"),
                   ("Power grids", "s. 24"), ("Social networks", "s. 25"), ("Traffic", "s. 31"), ("Your project", "s. 34")]
        tiles = []
        for k, (name, s) in enumerate(systems):
            fx, fy = 0.143 + (k % 4) * 0.205, 0.24 + (k // 4) * 0.16
            last = k == len(systems) - 1
            card_ = panel((fx, fy, 0.185, 0.13), fill=C_PALE if last else C_SILVER)
            nm = box_label(f"**{name}**", (fx, fy + 0.015, 0.185, 0.07), 14, color=C_INK)
            ss = box_label(s, (fx, fy + 0.075, 0.185, 0.04), 10, color=C_SLATE, weight=W_NORMAL)
            tiles.append(VGroup(card_, nm, ss))
        self.new_page("What we will **model**", say="""
            Over the semester we will model forests, epidemics, chemical clocks, neurons, fireflies, flocks,
            financial markets, animal coats, power grids, social networks and road traffic. The last tile is yours:
            the group project.""")
        self.reveal(*tiles, rt=1.6, lag=0.08)
        self.step(say="""
            The list looks varied, but the point is not the list. A small number of mathematical ideas keeps
            reappearing in all of these systems, and by the end you will recognise them anywhere.""")
        msg = txt("**Many systems. A handful of ideas.**", 18, at=(0.143, 0.75), color=C_OCEAN)
        self.reveal(msg)

        # ---------------------------------------------------------------- 5. course map
        parts = [("I", 1, 9, "Low-dimensional\ndynamics"), ("II", 10, 14, "Sync and\ncollective"),
                 ("III", 15, 18, "Randomness"), ("IV", 19, 22, "Patterns"), ("V", 23, 26, "Networks"),
                 ("VI", 27, 32, "Explorables,\nCA, traffic"), ("VII", 33, 40, "Exam and\nproject")]
        x0, W = 0.143, 0.80; u = W / 40; y, h = 0.43, 0.09
        segs, labels = [], []
        for k, (rn, a_, b_, name) in enumerate(parts):
            fx = x0 + (a_ - 1) * u; fw = (b_ - a_ + 1) * u
            seg = rect(fx + 0.002, y, fw - 0.004, h, fill=(C_ICE if k % 2 == 0 else C_PALE))
            segs.append(seg)
            rn_t = box_label(f"**{rn}**", (fx, y, fw, h), 15, color=C_OCEAN)
            nm = para(name, 10, w=SW(fw), color=C_INK, align="c", at=(fx, y + h + 0.025))
            rng = box_label(f"{a_}–{b_}", (fx, y - 0.1, fw, 0.04), 10, color=C_SLATE, weight=W_NORMAL)
            labels.append(VGroup(rn_t, nm, rng))
        self.new_page("The course **map**", say="""
            Here is the whole course on one line: forty sessions in seven parts. We start with low-dimensional
            dynamics, then synchronization and collective behaviour, randomness, pattern formation, networks,
            the explorables and discrete models, and we finish with the exam and the group project.""")
        self.play(LaggedStart(*[GrowFromEdge(s, LEFT) for s in segs], lag_ratio=0.15), run_time=1.6)
        self.live += segs
        self.reveal(*labels, rt=0.6)
        self.step(say="""
            The green dots are the twelve computer labs, spread through the course. The ring marks the exam,
            in session thirty-three.""")
        labs = [3, 6, 8, 12, 14, 18, 21, 22, 24, 26, 30, 32]
        dots = VGroup(*[Dot([X(x0 + (s - 0.5) * u), Y(y - 0.03), 0], radius=0.06, color=C_GREEN) for s in labs])
        exam = Circle(radius=0.08, stroke_color=C_EMBER, stroke_width=5).move_to([X(x0 + 32.5 * u), Y(y - 0.03), 0])
        leg = VGroup(Dot(radius=0.07, color=C_GREEN).move_to([X(0.143), Y(0.80), 0]),
                     txt("computer lab", 11, at=(0.155, 0.785), color=C_SLATE),
                     Circle(radius=0.08, stroke_color=C_EMBER, stroke_width=5).move_to([X(0.32), Y(0.80), 0]),
                     txt("exam", 11, at=(0.333, 0.785), color=C_SLATE))
        self.reveal(dots, exam, leg, lag=0.05, rt=1.0)

        # ---------------------------------------------------------------- 6. a typical unit
        boxes = [("Lecture", "the model and its\nanalysis, at the board"), ("Lab", "you implement and\nsimulate it in Python"),
                 ("Reuse", "your simulation returns\nin later lectures")]
        items = []
        for k, (head, line) in enumerate(boxes):
            fx = 0.143 + k * 0.28
            c_ = panel((fx, 0.28, 0.22, 0.24), fill=C_PALE if k == 1 else C_SILVER)
            hd = box_label(f"**{head}**", (fx, 0.30, 0.22, 0.07), 17, color=C_OCEAN)
            ln = para(line, 12, w=SW(0.2), color=C_INK, align="c", at=(fx + 0.01, 0.39))
            items.append(VGroup(c_, hd, ln))
        arrows = [line_f((0.143 + k * 0.28 + 0.225, 0.40), (0.143 + (k + 1) * 0.28 - 0.005, 0.40), C_GREEN, 2.5, arrow=True) for k in range(2)]
        mad = panel((0.143, 0.62, 0.36, 0.15), fill=WHITE, stroke=C_GREY)
        mad_t = txt("**Madrid**\none session per class, 80 minutes", 12, at=(0.16, 0.645), w=0.33)
        seg = panel((0.53, 0.62, 0.36, 0.15), fill=WHITE, stroke=C_GREY)
        seg_t = txt("**Segovia**\ntwo sessions back to back", 12, at=(0.547, 0.645), w=0.33)
        self.new_page("How a **unit** works", *items, *arrows, say="""
            Most topics follow the same rhythm. In a lecture we write down a model and analyse it at the board.
            In the next lab you implement it in Python and explore it. And the simulation you built comes back
            in later lectures, to show ideas that are hard to see on paper.""")
        self.step(say="""
            Madrid and Segovia follow exactly the same course. In Madrid each class is one session of eighty
            minutes. In Segovia two sessions run back to back, so a lecture and its lab often share one morning.""")
        self.reveal(VGroup(mad, mad_t), VGroup(seg, seg_t), lag=0.2)

        # ---------------------------------------------------------------- 7. assessment
        x0, W, y, h = 0.143, 0.80, 0.36, 0.13
        spec = [("Final exam", 30, C_OCEAN, "individual, multiple choice\nsession 33"),
                ("Group project", 40, C_MOSS, "report, poster, video and talk\nsessions 34–40"),
                ("Assignments", 30, C_EMBER, "Kuramoto, pattern formation,\nexplorables talk, participation")]
        bars, texts, x = [], [], x0
        for name, wgt, col, det in spec:
            fw = W * wgt / 100
            bars.append(rect(x + 0.002, y, fw - 0.004, h, fill=col))
            texts.append(box_label(f"**{wgt}%**", (x, y, fw, h), 24, color=WHITE))
            texts.append(txt(f"**{name}**\n{det}", 12, at=(x + 0.005, y + h + 0.04), w=fw - 0.01))
            x += fw
        self.new_page("How you are **assessed**", say="""
            Your grade has three parts. Thirty percent is the final exam, forty percent the group project,
            and thirty percent the assignments: two hand-ins, on the Kuramoto model and on pattern formation,
            plus a short talk in pairs and your participation in class.""")
        self.play(LaggedStart(*[GrowFromEdge(b, LEFT) for b in bars], lag_ratio=0.3), run_time=1.4)
        self.live += bars
        self.reveal(*texts, rt=0.6)
        self.step(say="""
            One rule to remember: you need at least three point five out of ten in the exam to pass the course,
            whatever your other grades. The exam asks what a model assumes and what it can claim, not for long
            calculations.""")
        warn = panel((0.143, 0.76, 0.5, 0.1), fill=C_PEACH)
        warn_t = box_label("You need **at least 3.5 / 10 in the exam** to pass", (0.143, 0.76, 0.5, 0.1), 14,
                           color=C_INK, weight=W_NORMAL, bweight=W_BOLD, bcolor=C_EMBER)
        self.reveal(VGroup(warn, warn_t))

        # ---------------------------------------------------------------- 8. the project
        steps_ = [("34", "Topics and\ngroups of three"), ("35–36", "How to write,\nplot and present"),
                  ("37–38", "Supervised\nwork sessions"), ("39–40", "Presentations\nand defence")]
        nodes = []
        for k, (s, line) in enumerate(steps_):
            cx = X(0.20 + k * 0.215)
            d = Circle(radius=0.48, fill_color=C_OCEAN if k == 3 else WHITE, fill_opacity=1,
                       stroke_color=C_OCEAN, stroke_width=4).move_to([cx, Y(0.34), 0])
            n_ = T(s, 12, WHITE if k == 3 else C_OCEAN, W_BOLD).move_to(d)
            ln = para(line, 12, w=SW(0.18), color=C_INK, align="c", at=(0.20 + k * 0.215 - 0.09, 0.44))
            nodes.append(VGroup(d, n_, ln))
        links = [Line([X(0.20 + k * 0.215) + 0.5, Y(0.34), 0], [X(0.20 + (k + 1) * 0.215) - 0.5, Y(0.34), 0],
                      color=C_GREY, stroke_width=3) for k in range(3)]
        chips = []
        for k, c in enumerate(["Written report", "Poster", "3-minute video", "15-minute talk"]):
            fx = 0.143 + k * 0.2
            chips.append(VGroup(panel((fx, 0.62, 0.18, 0.08), fill=C_PALE), box_label(c, (fx, 0.62, 0.18, 0.08), 12, color=C_INK)))
        q = txt("Be ready to defend your choices: //why this model, and not a simpler one?//", 13, at=(0.143, 0.78), color=C_OCEAN)
        self.new_page("The group **project**", *nodes, *links, say="""
            The project is where you show what you can do with the course. In session thirty-four you form groups
            of three and propose a topic. The next two sessions cover how to write, plot and present a model.
            Then come two supervised working sessions, and the presentations close the course.""")
        self.step(say="""
            You hand in four things: a written report, a poster, a three-minute video, and a fifteen-minute talk.
            At the talk, expect the question we will ask all semester: why this model, and not a simpler one?""")
        self.reveal(*chips, q, lag=0.15, rt=1.0)

        # ---------------------------------------------------------------- 9. attendance and re-sits
        def stat(fx, value, line, col):
            v = T(value, 54, col, W_BOLD).move_to([X(fx + 0.17), Y(0.40), 0])
            t = para(line, 13, w=SW(0.3), color=C_INK, align="c", at=(fx + 0.02, 0.52))
            return VGroup(v, t)
        s1 = stat(0.143, "80%", "minimum attendance. Below it you fail both the ordinary and the re-sit call.", C_OCEAN)
        s2 = stat(0.55, "8.0", "maximum grade at the June/July re-sit, one comprehensive exam that replaces all continuous assessment.", C_EMBER)
        self.new_page("Attendance and **re-sits**", s1, s2, say="""
            Two numbers from the university rules. You must attend at least eighty percent of the sessions;
            below that you fail both the ordinary and the re-sit call. And if you fail in the ordinary call,
            the re-sit in June or July is one comprehensive exam, with a maximum grade of eight.""")

        # ---------------------------------------------------------------- 10. generative AI
        def column(fx, head, col, mark, rows, tint):
            c_ = panel((fx, 0.25, 0.38, 0.47), fill=tint)
            m = mark(X(fx + 0.04), Y(0.31), col)
            h = txt(f"**{head}**", 15, at=(fx + 0.07, 0.29), color=col)
            body = txt("\n".join(rows), 13, at=(fx + 0.03, 0.40), w=0.33, ls=1.35)
            return VGroup(c_, m, h, body)
        ok = column(0.143, "ALLOWED", C_MOSS, check, ["Learning more about a topic", "Help writing Python code",
                                                      "Always say how you used it"], C_PALE)
        no = column(0.56, "NOT ALLOWED", C_EMBER, cross, ["Solving assignment exercises", "During the exam"], C_PEACH)
        unsure = txt("Not sure if a use is fine? Ask us before, not after.", 12, at=(0.143, 0.79), color=C_SLATE)
        self.new_page("Generative **AI**", ok, no, unsure, say="""
            Generative AI. You may use it to learn more about a topic and to help you write Python code, as long
            as you say how you used it. You may not use it to solve the assignment exercises, or during the exam.
            If you are not sure whether a use is fine, ask us before, not after.""")

        # ---------------------------------------------------------------- 11. before session 3
        rows = [("A laptop with Python and the course packages", "requirements.txt in the course repository"),
                ("A test plot that works at home", "session 3 starts coding straight away"),
                ("The textbook", "Strogatz, Nonlinear Dynamics and Chaos · IE Library, digital")]
        lines = []
        for k, (head, sub_) in enumerate(rows):
            fy = 0.27 + k * 0.15
            sq = Square(side_length=0.42, stroke_color=C_OCEAN, stroke_width=4).move_to([X(0.165), Y(fy + 0.035), 0])
            hd = txt(f"**{head}**", 15, at=(0.2, fy))
            sb = txt(sub_, 12, at=(0.2, fy + 0.055), color=C_SLATE)
            lines.append(VGroup(sq, hd, sb))
        url = txt("**daniprec.github.io/BAM-Applied-Math-Lab**", 14, at=(0.143, 0.76), color=C_OCEAN)
        url_l = txt("All notes, exercises and these slides", 11, at=(0.143, 0.81), color=C_SLATE)
        self.new_page("Before **session 3**", *lines, url, url_l, say="""
            Before session three, please have three things ready. A laptop with Python and the course packages
            installed. A test plot that already works at home, because the first lab starts coding straight away.
            And access to the textbook, Strogatz, which is available digitally through the library.
            All the notes, exercises and these slides are on the course website.""")
