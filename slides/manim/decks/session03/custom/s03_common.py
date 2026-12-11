"""Helpers shared by the Session 3 scenes: code blocks and checkpoint cards."""
from course.lecture import *
import sys
from ieslides.theme import PT, px

MONO = "Consolas"


def code_block(lines, at, w, pt=12, fill=None, pad=0.018):
    """Monospaced code on a light card. `lines` is a list of strings; `at` = (fx, fy) top-left; `w` slide fraction."""
    cw = Text("M" * 20, font=MONO, font_size=pt * PT).width / 20      # monospace character width
    rows, indent = [], []
    for s in lines:                                                    # Pango drops leading blanks: shift instead
        body = s.lstrip(" ")
        rows.append(Text(body or " ", font=MONO, font_size=pt * PT, color=C_INK))
        indent.append(len(s) - len(body) if body else 0)
    pitch = px(pt) * 1.4
    for i, r in enumerate(rows):
        r.move_to([X(at[0] + pad) + indent[i] * cw, Y(at[1] + pad) - (i + 0.5) * pitch, 0], aligned_edge=LEFT)
    h = 2 * pad + len(lines) * pitch / SH(1)
    card = rrect(at[0], at[1], w, h + 0.01, fill=fill or C_SILVER, stroke=None, adj=0.05)
    return VGroup(card, *rows)


def checkpoint(box, head, body, fg=C_MOSS, bg=C_PALE, pt=13):
    c_ = panel(box, fill=bg)
    h_ = txt(f"**{head}**", 11, at=(box[0] + 0.018, box[1] + 0.02), color=fg)
    b_ = txt(body, pt, at=(box[0] + 0.018, box[1] + 0.065), w=box[2] - 0.036, ls=1.1)
    return VGroup(c_, h_, b_)
