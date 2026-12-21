"""Slide base class + the YAML-driven section runner.

`IESlide`      : base Scene. Builds the slide *layout* from template elements (background, bubbles, logos ...),
                 keeps the slide number, the title and the "live" content, and switches layouts with a cross-fade.
`make_section` : builds a Scene class from a `slides:` section of a deck.yaml.

Typical hand-written scene:

    class Intro(IESlide):
        layout_name = "dark_glow_right"
        def build(self):
            t = para("A TITLE\\nON TWO LINES", 40, weight=W_LIGHT, at=(0.18, 0.2), w=SW(0.6))
            self.show(t, anim=[Write(t)], rt=1.5)
            self.next_slide()
            self.go(title("The next slide"), content, layout="dark_arc_top", n=2)
"""
from __future__ import annotations
import csv, importlib, os, sys
from pathlib import Path
from manim_slides import Slide
from .theme import *   # noqa

from .components import Pipeline, STEPS, fit, swap_title, find_problems, chip, grid

ANIMATE = os.environ.get("IESLIDES_ANIMATE", "1") != "0"
REPORT = os.environ.get("IESLIDES_REPORT")

class IESlide(Slide):
    skip_reversing = True      # reversed clips are only used by the desktop player; reversing can hang on long scenes
    layout_name: str | None = None
    show_number = True

    # ------------------------------------------------------------------ lifecycle
    def construct(self):
        self._beat = 1; self._problems = []
        self.layers: dict = {}; self.lname = None; self.numtxt = None
        self.ttl = None; self.live: list = []
        self.set_layout(self.layout_name or TEMPLATE.defaults.get("layout", "dark"))
        self.build()
        self._check()
        self.next_slide()
        self._write_report()

    def build(self): raise NotImplementedError

    # ------------------------------------------------------------------ template layers
    @property
    def tone(self): return TEMPLATE.tone(self.lname)
    @property
    def ink(self): return INK if self.tone == "light" else WHITE

    def element(self, eid: str):
        """One template element as a mobject (image or flat colour), placed by its rect."""
        e = TEMPLATE.elements[eid]; fx, fy, fw, fh = e["rect"]
        if "color" in e:
            m = Rectangle(width=SW(fw), height=SH(fh), fill_color=e["color"], fill_opacity=1, stroke_width=0)
        else:
            m = ImageMobject(asset(e["file"])); m.stretch_to_fit_width(SW(fw)); m.stretch_to_fit_height(SH(fh))
        m.move_to([X(fx + fw / 2), Y(fy + fh / 2), 0]); m.set_z_index(-1000 + TEMPLATE.order[eid])
        return m

    def set_layout(self, name, run_time=None):
        """Switch to layout `name`. Elements both layouts share stay put; the rest cross-fade.
        With run_time=None the change is immediate (returns []), otherwise returns animations to play."""
        ids = TEMPLATE.layout_ids(name); old = set(self.layers); new = set(ids); anims = []
        for k in old - new:
            m = self.layers.pop(k)
            if run_time is None: self.remove(m)
            else: anims.append(FadeOut(m))
        for k in ids:
            if k in new - old:
                m = self.layers[k] = self.element(k)
                if run_time is None: self.add(m)
                else: anims.append(FadeIn(m))
        self.lname = name
        return anims

    def set_number(self, n):
        if not self.show_number: return
        if self.numtxt is not None: self.remove(self.numtxt)
        self.numtxt = T(str(n), 10, self.ink, W_NORMAL).move_to([X(0.9665), Y(0.9615), 0]).set_z_index(50)
        self.add(self.numtxt)

    # ------------------------------------------------------------------ content flow
    def show(self, *mobs, anim=None, rt=0.6, shift=UP * 0.15):
        """Fade (or `anim=[...]`) new content in and remember it as live content (cleared by go())."""
        A = anim if anim else [FadeIn(m, shift=shift) for m in mobs]
        self.play(*A, run_time=rt); self.live += list(mobs)

    def go(self, ttl=None, *content, layout=None, n=None, rt=0.9, anims=(), keep=(), shift=UP * 0.15):
        """Replace the slide: old live content out, new title (morph / fade) + content in, optional layout cross-fade.
        ttl: a title() group, False to remove the title, None to keep it.  keep: live mobs to leave on screen."""
        A = []
        if layout and layout != self.lname: A += self.set_layout(layout, run_time=rt)
        if ttl is False:
            if self.ttl is not None: A.append(FadeOut(self.ttl)); self.ttl = None
        elif ttl is not None:
            A.append(swap_title(self.ttl, ttl, rt) if self.ttl is not None else FadeIn(ttl, shift=DOWN * 0.1)); self.ttl = ttl
        gone = [m for m in self.live if m not in keep]
        A += [FadeOut(m) for m in gone]
        A += [FadeIn(m, shift=shift) for m in content]
        A += list(anims)
        if A: self.play(*A, run_time=rt)
        self.live = [m for m in self.live if m in keep] + list(content)
        if n is not None: self.set_number(n)

    # ------------------------------------------------------------------ animation switch
    def play(self, *anims, **kw):
        if not ANIMATE:
            dt = 1.0 / config.frame_rate; kw["run_time"] = dt
            for a in anims:
                if hasattr(a, "run_time"):
                    try: a.run_time = dt
                    except Exception: pass
        return super().play(*anims, **kw)

    def wait(self, duration=1.0, **kw):
        return super().wait(duration if ANIMATE else 1.0 / config.frame_rate, **kw)

    # ------------------------------------------------------------------ layout report
    def next_slide(self, *a, **kw):
        if getattr(self, "_beat", None) is not None: self._check()
        # one extra frame so the clip ends on the *settled* state (a clip ending mid-fade leaves a ghost of the old slide)
        super().wait(2.0 / config.frame_rate)
        self._beat = getattr(self, "_beat", 0) + 1
        return super().next_slide(*a, **kw)

    def _check(self):
        for p in find_problems(self):
            msg = f"{type(self).__name__} beat {getattr(self, '_beat', '?')}: {p}"
            if msg not in self._problems: self._problems.append(msg)

    def _write_report(self):
        if REPORT and self._problems:
            with open(REPORT, "a", encoding="utf-8") as f: f.write("\n".join(self._problems) + "\n")

# =============================================================== YAML runner ==
def _load_csv(path):
    with open(path, newline="", encoding="utf-8") as f: return list(csv.DictReader(f))

class YamlSection(IESlide):
    """A `slides:` list from deck.yaml turned into a scene. Each slide may set `layout:` (template layout) and `notes:`."""
    cfg: dict = {}
    deck_dir: Path = Path(".")
    defaults: dict = {}

    def _opt(self, s, k, default=None): return s.get(k, self.cfg.get(k, self.defaults.get(k, default)))

    def build(self):
        self.n = self.cfg.get("number_from", 1) - 1
        for i, s in enumerate(self.cfg["slides"]):
            if i > 0: self.next_slide()
            fn = getattr(self, f"t_{s['type']}", None)
            if fn is None: raise ValueError(f"unknown slide type '{s['type']}'")
            self.n += 1
            fn(s, first=(i == 0))
            if s.get("notes"): self.notes = s["notes"]

    def _lay(self, s, default):
        return s.get("layout", self.cfg.get("layout", self.defaults.get("layout", default)))

    # ---- slide types ---------------------------------------------------------------------------
    def t_title(self, s, first=False):
        t = para(s["title"], 40, w=SW(0.6), weight=W_LIGHT, ls=0.83, color=self.ink, at=(0.18, 0.25), align="l")
        t = VGroup(*[ln for ln in t.lines]) if False else t
        parts = [t]
        if s.get("subtitle"):
            parts.append(para(s["subtitle"], 16, w=SW(0.45), color=self.ink, at=(0.18, 0.70)))
        self.go(False, *parts, layout=self._lay(s, "dark_glow_right"), n=self.n)

    def t_bullets(self, s, first=False):
        ttl = title(s["title"], self.tone); items = s["items"]; w = 0.6 if s.get("image") else 0.74
        blocks = []
        for it in items:
            b = para(it, 14, w=SW(w) - 0.4, color=self.ink, at=(0, 0)); d = Dot(radius=0.07, color=GREEN)
            d.move_to(b.lines[0].get_left() + LEFT * 0.3 + UP * 0.0)
            blocks.append(VGroup(d, b))
        col = VGroup(*blocks).arrange(DOWN, aligned_edge=LEFT, buff=0.35)
        col.move_to([X(0.16) + col.width / 2 + 0.3, Y(0.5) + 0.2, 0])
        show_all = self._opt(s, "reveal", "steps") != "steps"
        first_vis = VGroup(*blocks) if show_all else blocks[0]
        extra = []
        if s.get("image"):
            im = pic(s["image"], (0.62, 0.22, 0.34, 0.55), fit="contain"); extra.append(im)
        self.go(ttl, first_vis, *extra, layout=self._lay(s, "dark_arc_top"), n=self.n)
        if not show_all:
            for b in blocks[1:]: self.next_slide(); self.show(b)

    def t_quote(self, s, first=False):
        ttl = title(s.get("title", "Question"), self.tone)
        q = para(s["text"], 20, w=SW(0.62), color=self.ink, slant=ITALIC, at=(0.2, 0.46))
        lead = para(s.get("lead", ""), 16, w=SW(0.62), color=self.ink, at=(0.18, 0.32)) if s.get("lead") else VGroup()
        qm = T("“", 40, GREEN, W_BOLD).move_to([X(0.17), Y(0.5), 0])
        self.go(ttl, VGroup(lead, q, qm), layout=self._lay(s, "dark_arc_top"), n=self.n)

    def t_image(self, s, first=False):
        ttl = title(s["title"], self.tone); im = pic(s["src"], (0.18, 0.2, s.get("width", 0.7), 0.62), fit="contain")
        parts = [im]
        if s.get("caption"): parts.append(para(s["caption"], 10, w=SW(0.7), color=self.ink, at=(0.18, 0.86)))
        self.go(ttl, *parts, layout=self._lay(s, "dark_arc_top"), n=self.n)

    def t_bar_chart(self, s, first=False):
        """Horizontal bars from a CSV (label,value); `highlight:` names bars drawn in bright green."""
        ttl = title(s["title"], self.tone); rows = _load_csv(self.deck_dir / s["csv"])
        lab, val = s.get("label", "label"), s.get("value", "value")
        vals = [float(r[val]) for r in rows]; vmax = max(vals); hl = set(s.get("highlight", []))
        bars, texts = VGroup(), VGroup(); y0, dy, x0, W = 0.28, 0.095, 0.2, 0.62
        for k, r in enumerate(rows):
            on = r[lab] in hl
            b = rrect(x0, y0 + k * dy, max(0.006, W * vals[k] / vmax), 0.085, fill=(GREEN if on else FOREST), stroke=(MOSS if on else None), lw=1.5)
            t = para(f"**{vals[k]:g}{s.get('unit', '')}**\n**{r[lab]}**", 9, at=(x0 + max(0.006, W * vals[k] / vmax) + 0.01, y0 + k * dy + 0.004), color=WHITE)
            bars.add(b); texts.add(t)
        self.go(ttl, layout=self._lay(s, "dark_arc_top"), n=self.n)
        self.play(LaggedStart(*[GrowFromEdge(b, LEFT) for b in bars], lag_ratio=0.12), run_time=1.6)
        self.play(FadeIn(texts), run_time=0.6); self.live += [bars, texts]

    def t_formula(self, s, first=False):
        ttl = title(s["title"], self.tone); steps = s["steps"]
        cur = MathTex(steps[0], font_size=s.get("size", 64), color=self.ink); fit(cur, 10.5, 3.5).move_to([1.0, 0.4, 0])
        self.go(ttl, cur, layout=self._lay(s, "dark_arc_top"), n=self.n)
        for st in steps[1:]:
            self.next_slide(); nxt = MathTex(st, font_size=s.get("size", 64), color=self.ink); fit(nxt, 10.5, 3.5).move_to([1.0, 0.4, 0])
            self.play(TransformMatchingTex(cur, nxt), run_time=1.0); cur = nxt; self.live[-1] = cur

    def t_flow(self, s, first=False):
        ttl = title(s["title"], self.tone); boxes = s["boxes"]; n = len(boxes)
        w = min(0.2, 0.62 / n); xs = [0.2 + k * (0.62 / max(n - 1, 1)) * (1 - w / 0.62) for k in range(n)]
        cards = [rrect(0.18 + k * (0.74 / n), 0.4, w, 0.2, fill=(FOREST), stroke=LIME) for k in range(n)]
        labels = [label(f"**{b}**", 14, (0.18 + k * (0.74 / n), 0.4, w, 0.2)) for k, b in enumerate(boxes)]
        first_box = VGroup(cards[0], labels[0])
        self.go(ttl, first_box, layout=self._lay(s, "dark_arc_top"), n=self.n)
        for k in range(1, n):
            self.next_slide()
            a = line_f((0.18 + (k - 1) * (0.74 / n) + w, 0.5), (0.18 + k * (0.74 / n), 0.5), LIME, 2.25, arrow=True)
            g = VGroup(cards[k], labels[k]); self.play(GrowArrow(a), FadeIn(g, shift=RIGHT * 0.3), run_time=0.8); self.live += [a, g]

    def t_custom(self, s, first=False):
        """Escape hatch: `call: module:function` -> function(scene, cfg)."""
        mod, fn = s["call"].split(":")
        if str(self.deck_dir) not in sys.path: sys.path.insert(0, str(self.deck_dir))
        getattr(importlib.import_module(mod), fn)(self, s)

def make_section(cfg: dict, deck_dir, defaults=None, name="Section", module=None):
    cls = type(name, (YamlSection,), {"cfg": cfg, "deck_dir": Path(deck_dir), "defaults": defaults or {},
                                       "layout_name": cfg.get("layout")})
    if module: cls.__module__ = module
    return cls
