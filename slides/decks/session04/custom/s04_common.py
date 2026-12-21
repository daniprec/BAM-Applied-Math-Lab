"""Shared helpers for the Session 4 lecture deck."""
from course.lecture import *


def cover(title, subtitle):
    kicker = txt("BACHELOR IN APPLIED MATHEMATICS  ·  2026–27", 12, at=(0.47, 0.25), color=C_MOSS, weight=W_BOLD)
    ttl = para("MATHEMATICAL\n**MODELING**", 40, w=SW(0.46), color=C_INK, weight=W_LIGHT, bweight=W_BOLD,
               bcolor=C_OCEAN, ls=0.9, at=(0.47, 0.31))
    sub = txt(subtitle, 17, at=(0.47, 0.585), w=0.46)
    who = txt("David Gómez-Ullate  ·  Daniel Precioso", 12, at=(0.47, 0.75), color=C_SLATE)
    return kicker, ttl, sub, who


def card(box, label, body, fg=C_OCEAN, bg=C_ICE, label_size=11, body_size=13):
    return VGroup(panel(box, fill=bg), box_label(label, (box[0] + 0.01, box[1] + box[3] - 0.065, box[2] - 0.02, 0.05),
                       label_size, color=fg), txt(body, body_size, at=(box[0] + 0.025, box[1] + 0.055), w=box[2] - 0.05))


def fold_graph(box=(0.18, 0.22, 0.53, 0.48), xlim=(-2.2, 2.2), ylim=(-1.5, 2.8)):
    g = axes(box, [xlim[0], xlim[1], 1], [ylim[0], ylim[1], 1], x_label="x", y_label="μ")
    left = g.ax.plot(lambda x: x * x, x_range=[xlim[0], xlim[1], 0.02], color=C_ELECTRIC, stroke_width=5)
    zero = DashedLine(g.ax.c2p(xlim[0], 0), g.ax.c2p(xlim[1], 0), color=C_SLATE, stroke_width=2)
    return g, left, zero


def budworm_diagram(box=(0.15, 0.22, 0.54, 0.48), r=0.56):
    g = axes(box, [4, 16, 2], [0, 10, 2], x_label="k", y_label="x*")
    lower = g.ax.plot(lambda k: 0.68 + 0.22 * (k - 4), x_range=[4, 9.93, 0.03], color=C_MOSS, stroke_width=5)
    upper = g.ax.plot(lambda k: 7.7 - 0.23 * (k - 9.93), x_range=[6.45, 16, 0.03], color=C_MOSS, stroke_width=5)
    unstable = g.ax.plot(lambda k: 2.2 + 0.18 * (k - 6.45), x_range=[6.45, 9.93, 0.03], color=C_EMBER, stroke_width=4)
    f1 = DashedLine(g.ax.c2p(6.45, 0), g.ax.c2p(6.45, 8), color=C_SLATE, stroke_width=2, dash_length=0.08)
    f2 = DashedLine(g.ax.c2p(9.93, 0), g.ax.c2p(9.93, 8), color=C_SLATE, stroke_width=2, dash_length=0.08)
    return g, lower, upper, unstable, f1, f2
