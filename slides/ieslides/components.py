"""Reusable components: Pipeline strip, chips, tables, bars, title swapping, layout checks."""
from __future__ import annotations
from .theme import *  # noqa

# ---------------------------------------------------------------- Pipeline ---
ICONS: list = []   # pipeline icons: pass icons=[...] to Pipeline
STEPS = [("STEP 1", ""), ("STEP 2", ""), ("STEP 3", ""), ("STEP 4", "")]   # pass steps=[(label, description), ...]

class Pipeline(Group):
    """A four-step pipeline strip.

    mode='big' : four cards with icon + description (the overview slide)
    mode='bar' : strip along the bottom edge, active step filled green (persists across slides)
    `p.morph('bar', active=1)` returns ONE animation that moves / resizes / recolours the same mobjects.
    steps=[(label, description), ...] and icons=[asset, ...] make it reusable for other pipelines."""
    BIG = dict(x0=0.142, dx=0.2133, w=0.174, y=0.28, h=0.588)
    BAR = dict(x0=0.197, dx=0.1887, w=0.189, y=0.766, h=0.341)

    def __init__(self, mode="bar", active=None, steps=None, icons=None, arrows=True):
        super().__init__()
        self.mode, self.active, self.steps_cfg = mode, active, steps or STEPS
        self.icon_names = icons or ICONS[:len(self.steps_cfg)]
        n = len(self.steps_cfg); g = self.BIG if mode == "big" else self.BAR
        dx = g["dx"] if n == 4 else (0.77 if mode == "big" else 0.755) / n
        self.steps, self.arrows = [], []
        for i, (lab, desc) in enumerate(self.steps_cfg):
            fx = g["x0"] + i * dx; on = (active == i)
            box = rrect(fx, g["y"], g["w"], g["h"], fill=(GREEN if on else BLACK), stroke=LIME, lw=2.25, op=(0.5 if on and mode == "bar" else 1.0))
            icon = pic(self.icon_names[i], (fx + g["w"] / 2 - 0.03, g["y"] + (0.02 if mode == "big" else 0.014), 0.06, 0.12), fit="contain")
            if mode == "big":
                lab_m = para(f"**{lab}**\n\n{desc}".replace("\n\n", "\n\n"), 12, w=SW(g["w"]) - 0.35, bcolor=LIME, align="c",
                             box=(fx, g["y"] + 0.156, g["w"], 0.3), inset=0.175)
                d = VGroup()
            else:
                lab_m = para(f"**{lab}**", 9, w=SW(g["w"]) - 0.3, bcolor=(WHITE if on else LIME), align="c", box=(fx, 0.895, g["w"], 0.09), valign="mid", inset=0.15)
                d = VGroup()
            self.steps.append(Group(box, icon, lab_m, d))
            if arrows and i < n - 1 and mode == "big":
                ar = line_f((fx + g["w"], g["y"] + 0.294), (fx + dx, g["y"] + 0.294), LIME, 2.25, arrow=True, tip=0.12)
                self.arrows.append(ar)
        self.add(*self.steps, *self.arrows)

    def morph(self, mode=None, active="keep", run_time=1.0):
        mode = mode or self.mode; active = self.active if active == "keep" else active
        tgt = Pipeline(mode, active, self.steps_cfg, self.icon_names); anims = []
        for a, b in zip(self.steps, tgt.steps):
            anims += [Transform(a[0], b[0]), a[1].animate.become(b[1])]
            old_l, new_l = a[2], b[2]
            a.remove(old_l); a.add(new_l); new_l.set_opacity(0)
            anims += [FadeOut(old_l), new_l.animate.set_opacity(1)]
        if mode == "bar" and self.arrows:      # fade the connectors out ONCE, then forget them
            anims += [FadeOut(x) for x in self.arrows]
            self.remove(*self.arrows); self.arrows = []
        self.mode, self.active = mode, active
        return AnimationGroup(*anims, run_time=run_time)

    def highlight(self, active, run_time=0.6):
        return self.morph(self.mode, active, run_time)

# ------------------------------------------------------------------ chips -----
def chip(code, cx, cy, on=False, d=0.42):
    """Round project tag (P1.1, P2.3 ...): green when active/done, grey otherwise."""
    c = Circle(radius=d / 2, fill_color=(GREEN if on else GREY), fill_opacity=1, stroke_color=WHITE, stroke_width=sw(1.0)).move_to([cx, cy, 0])
    t = T(code, 4.6, WHITE if not on else BLACK, W_BOLD).move_to(c)
    return VGroup(c, t)

# ------------------------------------------------------------------ tables ----
def grid(box, col_w, row_h, fills=None, lw=1.0, line=WHITE):
    """Table frame. box=(fx,fy,fw,fh); col_w/row_h are fractions of the box (sum to 1).
    fills = {(r,c): colour}. Returns (VGroup, cell_box(r,c) -> (fx,fy,fw,fh) in slide fractions)."""
    bx, by, bw, bh = box
    xs = [bx]; [xs.append(xs[-1] + bw * c) for c in col_w]
    ys = [by]; [ys.append(ys[-1] + bh * r) for r in row_h]
    g = VGroup()
    for r in range(len(row_h)):
        for c in range(len(col_w)):
            f = (fills or {}).get((r, c))
            g.add(rect(xs[c], ys[r], xs[c + 1] - xs[c], ys[r + 1] - ys[r], fill=f or BLACK, stroke=line, lw=lw))
    cell = lambda r, c: (xs[c], ys[r], xs[c + 1] - xs[c], ys[r + 1] - ys[r])
    return g, cell

# ------------------------------------------------------------- fit helpers ---
def fit(mob, max_w, max_h=None):
    s = min(1.0, max_w / max(mob.width, 1e-6), (max_h / max(mob.height, 1e-6)) if max_h else 1.0)
    return mob.scale(s) if s < 1 else mob

# --------------------------------------------------------------- titles ------
def _words(m): return {w.lower() for w in getattr(m, "plain", "").replace("\n", " ").split() if len(w) > 2}

def title_words(g):
    return {t.plain.lower().strip(".,:;?!") for ln in g.lines for t in ln if len(t.plain) > 2}

def swap_title(old, new, run_time=0.8):
    """Morph when a word survives between titles, otherwise cross-fade (returns one animation)."""
    if title_words(old) & title_words(new):
        return TransformMatchingShapes(old, new, run_time=run_time)
    return AnimationGroup(FadeOut(old, shift=UP * 0.12), FadeIn(new, shift=UP * 0.12), lag_ratio=0.3, run_time=run_time)

# ------------------------------------------------------------ layout checks --
def find_problems(scene, frame_pad=0.05):
    """Human-readable layout problems: text outside the frame or spilling out of the card it sits in."""
    out = []; fw, fh = config.frame_width / 2, config.frame_height / 2; flat = []
    def walk(m):
        flat.append(m)
        for s in getattr(m, "submobjects", []): walk(s)
    for m in scene.mobjects: walk(m)
    texts = [m for m in flat if isinstance(m, Text) and len(m.submobjects) > 0 and m.get_fill_opacity() > 0.05]
    boxes = [m for m in flat if isinstance(m, (RoundedRectangle, Rectangle)) and m.get_fill_opacity() > 0.5 and m.width > 0.6 and m.height > 0.4]
    for t in texts:
        l, r, b, u = t.get_left()[0], t.get_right()[0], t.get_bottom()[1], t.get_top()[1]
        if l < -fw - frame_pad or r > fw + frame_pad or b < -fh - frame_pad or u > fh + frame_pad:
            out.append(f"text off-frame: '{getattr(t, 'plain', '')[:40]}'")
        c = t.get_center()
        for bx in boxes:
            inside = bx.get_left()[0] <= c[0] <= bx.get_right()[0] and bx.get_bottom()[1] <= c[1] <= bx.get_top()[1]
            if inside and (l < bx.get_left()[0] - 0.03 or r > bx.get_right()[0] + 0.03 or b < bx.get_bottom()[1] - 0.03 or u > bx.get_top()[1] + 0.03):
                out.append(f"text spills out of box: '{getattr(t, 'plain', '')[:40]}'"); break
    return out
