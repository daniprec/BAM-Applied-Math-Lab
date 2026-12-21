"""Course layer on top of ieslides: one `Lecture` base class and a few helpers for maths slides.

A lecture scene is a sequence of PAGES. A page is what a student sees in the PDF; inside a page,
`step()` adds a click (a highlight, a curve, a callout) that only exists in the HTML. The PDF builder
(build.py) keeps the final frame of each page and drops every in-between state.

    class Intro(Lecture):
        first_page = 1
        def build(self):
            self.new_page("A **TITLE**", para(...), say="Narration for this click.")
            self.step(say="Narration for the next click.")
            self.highlight(eq, 2, 0, "growth rate")

Narration (`say=`) is stored per click: it becomes the presenter notes of the HTML (key S) and the
script that build_video.py voices with the Andrew voice.
"""
from __future__ import annotations
import json
from pathlib import Path
import numpy as np
from ieslides.api import *  # noqa: F401,F403

# ------------------------------------------------------------------ colours (IE tokens, print-friendly)
P = PAL
C_INK, C_OCEAN, C_GREEN, C_MOSS = P["ink"], P["ocean"], P["green"], P["moss"]
C_EMBER, C_ELECTRIC, C_SLATE, C_GREY = P["ember"], P["electric"], P["slate"], P["grey"]
C_PALE, C_ICE, C_PEACH, C_SILVER = P["pale"], P["ice"], P["peach"], P["silver"]
# highlight pairs: (text colour, tint behind the term). All text colours pass WCAG AA on white.
HL = [(C_ELECTRIC, C_ICE), (C_MOSS, C_PALE), (C_EMBER, C_PEACH), (C_OCEAN, C_SILVER)]

BODY, SMALL, TINY = 15, 12, 10          # PowerPoint points (ieslides convention)


def heading(text, w=0.79):
    """Slide title: Montserrat Light, upper case; **bold** words in IE Ocean Blue."""
    return para(text.upper(), 24, w=SW(w), color=C_INK, weight=W_LIGHT, bweight=W_BOLD,
                bcolor=C_OCEAN, ls=0.83, at=(0.143, 0.078))


def txt(text, pt=BODY, at=None, w=None, color=None, **kw):
    """Body text (dark ink by default). `w` is a slide fraction."""
    return para(text, pt, w=SW(w) if w else None, color=color or C_INK, at=at, **kw)


def box_label(text, box, pt=BODY, color=None, weight=W_MED, **kw):
    return para(text, pt, color=color or C_INK, weight=weight, align="c", box=box, valign="mid", **kw)


def panel(box, fill=None, stroke=None, lw=1.5):
    """Rounded card for light slides."""
    return rrect(*box, fill=fill or C_SILVER, stroke=stroke, lw=lw, adj=0.08)


def tex(*parts, size=60, color=None):
    """MathTex in ink; keep the pieces you want to highlight as separate arguments."""
    return MathTex(*parts, font_size=size, color=color or C_INK)


def axes(box, x_range, y_range, x_label=None, y_label=None, numbers=True):
    """Light, thin axes placed in a slide-fraction box."""
    cx, cy, w, h = X(box[0] + box[2] / 2), Y(box[1] + box[3] / 2), SW(box[2]), SH(box[3])
    ax = Axes(x_range=x_range, y_range=y_range, x_length=w, y_length=h, tips=False,
              axis_config={"color": C_SLATE, "stroke_width": 2, "include_ticks": True, "tick_size": 0.05,
                           "font_size": 22, "decimal_number_config": {"color": C_SLATE, "num_decimal_places": 0}})
    if numbers:
        ax.x_axis.add_numbers(color=C_SLATE, font_size=22)
        ax.y_axis.add_numbers(color=C_SLATE, font_size=22)
    ax.move_to([cx, cy, 0])
    g = VGroup(ax)
    if x_label:
        xl = T(x_label, SMALL, C_SLATE).next_to(ax.x_axis, DOWN, buff=0.45).align_to(ax.x_axis, RIGHT); g.add(xl)
    if y_label:
        yl = T(y_label, SMALL, C_SLATE).next_to(ax.y_axis, UP, buff=0.15).align_to(ax.y_axis, LEFT); g.add(yl)
    g.ax = ax
    return g


class Lecture(IESlide):
    """Base scene for course slides: pages, clicks, narration and the page index for the PDF."""
    first_page = 1
    layout_name = "content"

    # ---------------------------------------------------------------- lifecycle
    def construct(self):
        self.page_no = self.first_page - 1
        self._ends: list[int] = []
        self._say: dict[int, list[str]] = {}
        self._started = False
        super().construct()
        self._dump()

    def _dump(self):
        last = len(self._slides) - 1
        ends = sorted(set(self._ends + [last]))
        out = Path.cwd() / "pages"; out.mkdir(exist_ok=True)
        (out / f"{type(self).__name__}.json").write_text(json.dumps({
            "first_page": self.first_page, "pages": ends,
            "narration": {str(k): " ".join(v) for k, v in sorted(self._say.items())}}, indent=1), encoding="utf-8")

    # ---------------------------------------------------------------- narration
    def say(self, text):
        """Narration for the current click: presenter notes in the HTML + voice-over script."""
        if not text: return
        k = len(self._slides)
        self._say.setdefault(k, []).append(" ".join(text.split()))
        self._base_slide_config.notes = " ".join(self._say[k])

    # ---------------------------------------------------------------- clicks and pages
    def step(self, say=None):
        """A click inside the current page (HTML only)."""
        self.next_slide(); self.say(say)

    def new_page(self, ttl=None, *content, layout=None, say=None, rt=0.8, keep=(), number=True, **kw):
        """Close the current page and show the next one. `ttl` is title text (str), False (no title) or None (keep)."""
        if self._started:
            self.next_slide(); self._ends.append(len(self._slides) - 1)
        self._started = True
        self.page_no += 1
        self.say(say)
        t = heading(ttl) if isinstance(ttl, str) else ttl
        self.go(t, *content, layout=layout or "content", rt=rt, keep=keep, **kw)
        if number:
            self.set_number(self.page_no)
        elif self.numtxt is not None:
            self.remove(self.numtxt); self.numtxt = None

    def reveal(self, *mobs, rt=0.6, lag=0.0, shift=UP * 0.12):
        """Fade new content in (kept on the page until the next page)."""
        if lag:
            self.play(LaggedStart(*[FadeIn(m, shift=shift) for m in mobs], lag_ratio=lag), run_time=rt)
        else:
            self.play(*[FadeIn(m, shift=shift) for m in mobs], run_time=rt)
        self.live += list(mobs)

    def add_live(self, *mobs):
        self.add(*mobs); self.live += list(mobs)

    # ---------------------------------------------------------------- equation highlights
    def highlight(self, eq, idx, hl=0, label=None, side=DOWN, pt=SMALL, label_w=0.2, buff=0.18, rt=0.8, shift=None):
        """Tint one piece of a MathTex, colour it, and explain it with a brace + label.
        idx: index of the piece (int) or a list of indices treated as one block. hl: index into HL."""
        fg, bg = HL[hl % len(HL)]
        if isinstance(idx, Mobject):
            part = idx                                   # any glyph or group, e.g. eq[5][2]
        else:
            idxs = idx if isinstance(idx, (list, tuple)) else [idx]
            part = VGroup(*[eq[i] for i in idxs])
        tint = SurroundingRectangle(part, buff=0.07, corner_radius=0.08, stroke_width=0,
                                    fill_color=bg, fill_opacity=1).set_z_index(-5)
        anims = [FadeIn(tint), part.animate.set_color(fg)]
        extra = [tint]
        if label:
            br = Brace(part, side, color=fg, buff=0.1, sharpness=2)
            lab = para(label, pt, w=SW(label_w), color=fg, weight=W_MED, align="c")
            lab.next_to(br, side, buff=buff)
            if shift is not None: lab.shift(shift)
            anims += [GrowFromCenter(br), FadeIn(lab, shift=side * 0.1)]
            extra += [br, lab]
        self.play(*anims, run_time=rt)
        self.live += extra
        return extra
