"""Shared helpers for the Session 5 lecture deck."""
from course.lecture import *


def cover(subtitle):
    kicker = txt("BACHELOR IN APPLIED MATHEMATICS  ·  2026–27", 12, at=(0.47, 0.25), color=C_MOSS, weight=W_BOLD)
    ttl = para("MATHEMATICAL\n**MODELING**", 40, w=SW(0.46), color=C_INK, weight=W_LIGHT, bweight=W_BOLD,
               bcolor=C_OCEAN, ls=0.9, at=(0.47, 0.31))
    sub = txt(subtitle, 17, at=(0.47, 0.585), w=0.46)
    who = txt("David Gómez-Ullate  ·  Daniel Precioso", 12, at=(0.47, 0.75), color=C_SLATE)
    return kicker, ttl, sub, who


def card(box, label, body, fg=C_OCEAN, bg=C_ICE, label_size=11, body_size=13):
    return VGroup(panel(box, fill=bg), box_label(label, (box[0] + 0.01, box[1] + box[3] - 0.065, box[2] - 0.02, 0.05),
                       label_size, color=fg), txt(body, body_size, at=(box[0] + 0.025, box[1] + 0.055), w=box[2] - 0.05))


def sir_curves(box=(0.15, 0.23, 0.57, 0.45)):
    g = axes(box, [0, 40, 10], [0, 1, 0.2], x_label="time", y_label="fraction")
    s = g.ax.plot(lambda t: 0.999 * np.exp(-0.02 * t) + 0.03 * (1 - np.exp(-0.02 * t)), x_range=[0, 40, 0.1], color=C_ELECTRIC, stroke_width=5)
    i = g.ax.plot(lambda t: 0.001 + 0.30 * np.exp(-((t - 17) / 7) ** 2), x_range=[0, 40, 0.1], color=C_EMBER, stroke_width=5)
    r = g.ax.plot(lambda t: 1 - (0.999 * np.exp(-0.02 * t) + 0.03 * (1 - np.exp(-0.02 * t))) - (0.001 + 0.30 * np.exp(-((t - 17) / 7) ** 2)),
                  x_range=[0, 40, 0.1], color=C_MOSS, stroke_width=5)
    return g, s, i, r
