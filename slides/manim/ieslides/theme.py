"""Design tokens, geometry and text/shape helpers.  Everything visual flows from here.

* The **template** (templates/<name>/template.yaml) owns palette, typography, elements and layouts.
  `theme.py` loads it and exposes the palette as constants (GREEN, FOREST, WHITE, ...).
* Geometry is expressed in **slide fractions** (0..1 of width/height), exactly like a PowerPoint
  shape position.  `X(f) Y(f) SW(f) SH(f)` convert to manim units; `rrect(fx, fy, fw, fh)` etc. place shapes.
* Text sizes are **PowerPoint points on a 10 in wide slide** (title 24, body 13, caption 8), so a slide
  can be rebuilt from a .pptx without re-tuning sizes.  `para()` wraps text and places baselines the way
  PowerPoint does (first baseline = box top + 0.968 em, pitch = 1.219 em).
"""
from __future__ import annotations
import json, os, re
from pathlib import Path
import numpy as np
from manim import *  # noqa: F401,F403
from manim import config

PKG_ASSETS = Path(os.environ.get("IESLIDES_ASSETS") or Path(__file__).resolve().parents[2] / "assets")   # the ONE shared asset folder at the repo root
PKG_TEMPLATES = Path(__file__).parent / "templates"

# ------------------------------------------------------------------ template ----
from .template import Template  # noqa: E402

def _load():
    name = os.environ.get("IESLIDES_TEMPLATE", "scitech_course")
    ov = json.loads(os.environ.get("IESLIDES_TEMPLATE_OVERRIDES", "{}") or "{}")
    return Template.load(name, ov)

TEMPLATE = _load()
PAL = TEMPLATE.palette
for _k, _v in PAL.items():                      # GREEN, LIME, FOREST, MOSS, PALE, BLACK, CHARCOAL, WHITE, ...
    globals()[_k.upper()] = _v
FONT = TEMPLATE.data.get("typography", {}).get("family", "Montserrat")

# ------------------------------------------------------------------ geometry ----
FW, FH = 16 / 9 * 8.0, 8.0          # manim frame is 14.222 x 8 units
PT = 1.4222                          # manim font_size per PowerPoint point (10 in slide)
EMU = FW / 10 / 72                   # manim units per PowerPoint point (0.01975)
config.pixel_width, config.pixel_height = 1920, 1080
config.background_color = PAL.get("charcoal", "#222222")

def X(f): return (f - 0.5) * FW
def Y(f): return (0.5 - f) * FH
def SW(f): return f * FW
def SH(f): return f * FH
def px(pt): return pt * EMU
def sw(pt): return pt * 1.975         # PowerPoint line width (pt) -> manim stroke_width

# ------------------------------------------------------------------ assets ------
_ASSET_DIRS: list[Path] = []

def set_asset_dirs(*dirs):
    _ASSET_DIRS[:] = [Path(d) for d in dirs]

def asset(name: str) -> str:
    """Find an asset in <repo>/assets/ (all images live there: logos, people, photos, icons, charts, maps, template images ...).
    A deck may still ship an optional decks/<name>/assets/ that is searched first (IESLIDES_ASSET_DIRS) to override a shared file."""
    for d in [*_ASSET_DIRS, *(Path(p) for p in os.environ.get("IESLIDES_ASSET_DIRS", "").split(os.pathsep) if p), PKG_ASSETS]:
        p = d / name
        if p.exists():
            return str(p)
    raise FileNotFoundError(f"asset '{name}' not found in deck assets or package assets")


CACHE = Path(os.environ.get("IESLIDES_CACHE", Path.cwd() / "build" / "_cache"))

# ------------------------------------------------------------------ text --------
_DESC = set("gjpqyQç")
W_LIGHT, W_NORMAL, W_MED, W_BOLD = "LIGHT", NORMAL, "MEDIUM", BOLD

_FLOAT = set("-–—+=*°º\"'“”‘’·•~")
_LOW = set(",;()[]{}/|_")

def _baseline(t, s, pt):
    """Baseline offset (manim units) of text `t` relative to its centre, from flat-bottomed glyphs."""
    chars = [c for c in s if not c.isspace()]
    subs = t.submobjects; em = px(pt)
    if len(subs) == len(chars):
        bs = [g.get_bottom()[1] for g, c in zip(subs, chars) if (c.isalnum() and c not in _DESC) or c in "&%$#@!?.:"]
        if bs:
            return float(np.median(bs)) - t.get_center()[1]
    if all(c in _FLOAT for c in chars): return -0.33 * em           # dashes, quotes: float above the baseline
    if any(c in _LOW for c in chars): return t.get_bottom()[1] - t.get_center()[1] + 0.2 * em
    return t.get_bottom()[1] - t.get_center()[1] + 0.2 * em

def T(s, pt=12, color=None, weight=W_NORMAL, slant=NORMAL, **kw):
    """One-line Montserrat text. `pt` = PowerPoint points. Carries `.bl` (baseline offset from centre)."""
    color = WHITE if color is None else color
    t = Text(s, font=FONT, font_size=pt * PT, color=color, weight=weight, slant=slant, disable_ligatures=True, **kw)
    t.pt, t.plain = pt, s
    t.bl = _baseline(t, s, pt)
    return t

_WCACHE: dict = {}
def _wid(word, pt, weight, slant):
    k = (word, round(pt, 2), weight, slant)
    if k not in _WCACHE:
        _WCACHE[k] = T(word, pt, WHITE, weight, slant).width
    return _WCACHE[k]

def _space(pt, weight):
    return (0.33 if weight in (W_BOLD, "BOLD") else 0.31) * px(pt)

_MARK = re.compile(r"(\*\*.+?\*\*|//.+?//)")

def _tokens(line):
    """'plain **bold** //italic//' -> [(word, style, glued)]; glued = no whitespace before it (e.g. '**a**,')."""
    out = []; prev_ws = True
    for raw in _MARK.split(line):
        if not raw: continue
        seg, st = raw, ""
        if raw.startswith("**") and raw.endswith("**") and len(raw) > 4: seg, st = raw[2:-2], "b"
        elif raw.startswith("//") and raw.endswith("//") and len(raw) > 4: seg, st = raw[2:-2], "i"
        ws = seg.split()
        if ws:
            for k, w in enumerate(ws):
                out.append((w, st, k == 0 and not prev_ws and not seg[:1].isspace()))
        prev_ws = seg[-1:].isspace() if seg else prev_ws
    return out

def para(text, pt=12, w=None, color=None, weight=W_NORMAL, bweight=W_BOLD, align="l", ls=1.0,
         bcolor=None, slant=NORMAL, at=None, box=None, valign="top", inset=0.0):
    """Wrapped, baseline-correct paragraph.

    text    : '\\n' = hard line break; **bold** and //italic// inline markup.
    w       : wrap width in manim units (or taken from box).  align: l c r j (justify).
    at      : (fx, fy) top-left of a PowerPoint text box, in slide fractions.
    box     : (fx, fy, fw, fh) text box; with valign top|mid|bot the block is placed inside it.
    Returns a VGroup of lines (each a VGroup of words); `.lines`, `.bbox_w`, `.pitch` are attached."""
    color = WHITE if color is None else color
    if box is not None:
        bx, by, bw, bh = box
        if w is None: w = SW(bw) - 2 * inset
    em = px(pt); pitch = em * 1.219 * ls
    # ---- wrap
    rows = []
    text = re.sub(r"(\*\*|//)(.+?)\1", lambda m: m.group(1) + m.group(2).replace("\n", m.group(1) + "\n" + m.group(1)) + m.group(1), text, flags=re.S)
    for hard in text.split("\n"):
        toks = _tokens(hard)
        if not toks: rows.append([]); continue
        cur, cw = [], 0.0
        sp = _space(pt, weight)
        for (wd, st, gl) in toks:
            ww = _wid(wd, pt, bweight if st == "b" else weight, ITALIC if st == "i" else slant)
            add = ww if (not cur or gl) else sp + ww
            if cur and not gl and w is not None and cw + add > w + 1e-6:
                rows.append(cur); cur, cw = [(wd, st, False)], ww
            else:
                cur.append((wd, st, gl)); cw += add
        rows.append(cur)
    # ---- build
    lines = VGroup(); sp = _space(pt, weight)
    widths = []
    for i, toks in enumerate(rows):
        base_y = -i * pitch
        words = []
        for (wd, st, gl) in toks:
            t = T(wd, pt, (bcolor or color) if st == "b" else color,
                  bweight if st == "b" else weight, ITALIC if st == "i" else slant)
            t._gl = gl; words.append(t)
        tw = sum(t.width for t in words); n = len(words)
        nsp = sum(1 for t in words[1:] if not t._gl)
        gap = sp
        if align == "j" and w and nsp > 0 and i < len(rows) - 1 and rows[i + 1] != []:
            gap = (w - tw) / nsp
        line_w = tw + gap * nsp
        widths.append(line_w)
        x = 0.0
        for k, t in enumerate(words):
            if k and not t._gl: x += gap
            t.move_to([x + t.width / 2, base_y - t.bl, 0]); x += t.width
        lines.add(VGroup(*words))
    W = w if w is not None else (max(widths) if widths else 0)
    for ln, lw in zip(lines, widths):
        if not len(ln): continue
        off = {"l": 0, "c": (W - lw) / 2, "r": W - lw, "j": 0}[align]
        ln.shift(RIGHT * off)
    g = lines
    g.lines, g.bbox_w, g.pitch, g.pt, g.W = list(lines), W, pitch, pt, W
    # ---- place (local frame: x=0 left of text box, y=0 first baseline)
    asc = 0.968 * em * ls
    if box is not None:
        n = max(len(rows), 1); blockh = n * pitch
        top = {"top": Y(by), "mid": Y(by + bh / 2) + blockh / 2, "bot": Y(by + bh) + blockh}[valign]
        g.shift(RIGHT * (X(bx) + inset) + UP * (top - asc))
    elif at is not None:
        g.shift(RIGHT * X(at[0]) + UP * (Y(at[1]) - asc))
    return g

def label(text, pt, box, color=None, weight=W_BOLD, **kw):
    """Centered text block inside a (fx, fy, fw, fh) box."""
    return para(text, pt, color=color, weight=weight, align="c", box=box, valign="mid", **kw)

def title(text, tone=None, at=(0.143, 0.078), w=0.79, pt=24):
    """Template title: Montserrat Light, upper-case; **bold** marks the emphasised words. '\\n' = line break."""
    col = INK if tone == "light" else WHITE
    return para(text.upper().replace("**", "§§").replace("§§", "**"), pt, w=SW(w), color=col,
                weight=W_LIGHT, bweight=W_BOLD, ls=0.83, at=at)

# ------------------------------------------------------------------ shapes (slide-fraction boxes) ----
def _box(fx, fy, fw, fh): return X(fx + fw / 2), Y(fy + fh / 2), SW(fw), SH(fh)

def rrect(fx, fy, fw, fh, fill=BLACK, stroke=LIME, lw=2.25, adj=0.16667, op=1.0):
    cx, cy, w, h = _box(fx, fy, fw, fh)
    m = RoundedRectangle(corner_radius=adj * min(w, h), width=w, height=h,
                         fill_color=fill or BLACK, fill_opacity=op if fill else 0,
                         stroke_color=stroke or WHITE, stroke_width=sw(lw) if stroke else 0)
    return m.move_to([cx, cy, 0])

def rect(fx, fy, fw, fh, fill=BLACK, stroke=None, lw=1.0, op=1.0):
    cx, cy, w, h = _box(fx, fy, fw, fh)
    m = Rectangle(width=w, height=h, fill_color=fill or BLACK, fill_opacity=op if fill else 0,
                  stroke_color=stroke or WHITE, stroke_width=sw(lw) if stroke else 0)
    return m.move_to([cx, cy, 0])

def oval(fx, fy, fw, fh, fill=BLACK, stroke=None, lw=0.6, op=1.0):
    cx, cy, w, h = _box(fx, fy, fw, fh)
    m = Ellipse(width=w, height=h, fill_color=fill or BLACK, fill_opacity=op if fill else 0,
                stroke_color=stroke or WHITE, stroke_width=sw(lw) if stroke else 0)
    return m.move_to([cx, cy, 0])

def card(w, h, fill=BLACK, stroke=LIME, lw=2.25, r=0.25):
    """Free-size rounded card in manim units."""
    return RoundedRectangle(corner_radius=r, width=w, height=h, fill_color=fill, fill_opacity=1,
                            stroke_color=stroke, stroke_width=sw(lw))

def line_f(p, q, color=LIME, lw=2.25, arrow=False, tip=0.14):
    a, b = [X(p[0]), Y(p[1]), 0], [X(q[0]), Y(q[1]), 0]
    if arrow:
        return Arrow(a, b, buff=0, color=color, stroke_width=sw(lw), tip_length=tip, max_tip_length_to_length_ratio=0.5,
                     max_stroke_width_to_length_ratio=100)
    return Line(a, b, color=color, stroke_width=sw(lw))

# ------------------------------------------------------------------ pictures ----
def _cropped(name, crop):
    """Cached crop of an asset; crop=(fx, fy, fw, fh) as fractions of the source image."""
    from PIL import Image
    src = Path(asset(name)); tag = "_".join(f"{v:.4f}" for v in crop)
    out = _cache(f"crop_{src.stem}_{src.stat().st_size}_{tag}.png")
    if not out.exists():
        im = Image.open(src).convert("RGBA"); w, h = im.size
        fx, fy, fw, fh = crop
        im.crop((round(fx * w), round(fy * h), round((fx + fw) * w), round((fy + fh) * h))).save(out)
    return str(out)

def pic(name, box=None, fit="fill", crop=None, **kw):
    """ImageMobject from an asset; `box`=(fx,fy,fw,fh) stretches/places it like a PowerPoint picture.
    `crop`=(fx,fy,fw,fh) keeps only that part of the source image (fractions) - crop here, never in the asset file."""
    m = ImageMobject(_cropped(name, crop) if crop else asset(name))
    if box is not None:
        cx, cy, w, h = _box(*box)
        if fit == "contain":
            s = min(w / m.width, h / m.height); m.scale(s)
        else:
            m.stretch_to_fit_width(w); m.stretch_to_fit_height(h)
        m.move_to([cx, cy, 0])
    return m

def _cache(name):
    CACHE.mkdir(parents=True, exist_ok=True); return CACHE / name

def photo_circle(name, box, ring=WHITE, lw=2.2, crop=None):
    """Circular crop of a photo (+ring) as one Group.  box = (fx, fy, fw, fh) of the ring."""
    from PIL import Image, ImageDraw
    src = Path(asset(name)); out = _cache(f"circ_{src.stem}_{src.stat().st_size}.png")
    if not out.exists():
        im = Image.open(src).convert("RGBA"); w, h = im.size; s = min(w, h)
        l, t = (w - s) // 2, (h - s) // 4 if crop is None else int(crop * h)
        im = im.crop((l, t, l + s, t + s)).resize((512, 512))
        mask = Image.new("L", (512, 512), 0); ImageDraw.Draw(mask).ellipse((0, 0, 511, 511), fill=255)
        im.putalpha(mask); im.save(out)
    cx, cy, w, h = _box(*box)
    m = ImageMobject(str(out)).stretch_to_fit_width(w).stretch_to_fit_height(h).move_to([cx, cy, 0])
    r = Ellipse(width=w, height=h, stroke_color=ring, stroke_width=sw(lw), fill_opacity=0).move_to([cx, cy, 0])
    return Group(m, r)

def round_pic(name, box, radius=0.05, stroke=None):
    """Picture with rounded corners (radius as fraction of the shorter side)."""
    from PIL import Image, ImageDraw
    src = Path(asset(name)); out = _cache(f"rnd_{src.stem}_{src.stat().st_size}_{radius}.png")
    if not out.exists():
        im = Image.open(src).convert("RGBA"); w, h = im.size
        mask = Image.new("L", (w, h), 0); ImageDraw.Draw(mask).rounded_rectangle((0, 0, w - 1, h - 1), int(radius * min(w, h)), fill=255)
        im.putalpha(mask); im.save(out)
    cx, cy, w, h = _box(*box)
    return ImageMobject(str(out)).stretch_to_fit_width(w).stretch_to_fit_height(h).move_to([cx, cy, 0])

# ------------------------------------------------------------------ animations ----
class Wipe(Animation):
    """Reveal an ImageMobject by wiping a mask across it (direction = side the wipe starts from)."""
    def __init__(self, img, direction=RIGHT, **kw):
        super().__init__(img, introducer=True, **kw)
        self.direction = np.array(direction)
    def begin(self):
        self.full = self.mobject.pixel_array.copy()
        if self.full.shape[-1] == 3:
            self.full = np.concatenate([self.full, np.full(self.full.shape[:2] + (1,), 255, np.uint8)], -1)
        super().begin()
    def interpolate_mobject(self, alpha):
        a = self.full.copy(); h, w = a.shape[:2]
        if self.direction[0] > 0: a[:, int(w * alpha):, 3] = 0
        elif self.direction[0] < 0: a[:, : w - int(w * alpha), 3] = 0
        elif self.direction[1] < 0: a[int(h * alpha):, :, 3] = 0
        else: a[: h - int(h * alpha), :, 3] = 0
        self.mobject.pixel_array = a
    def clean_up_from_scene(self, scene):
        self.mobject.pixel_array = self.full
        super().clean_up_from_scene(scene)

def mix(a, b, t): return interpolate_color(ManimColor(a), ManimColor(b), t)

# ------------------------------------------------------------------ backwards-compatible aliases ----
OCEAN, SEA, LIGHT, ICE, MIDNIGHT, MARINE = BLACK, GREEN, PALE, PALE, FOREST, MOSS
TANGERINE, LEMON, BG = "#FF7B31", "#FBCA1E", PAL.get("charcoal", "#222222")
