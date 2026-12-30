"""Plots for the dashboard. PROVIDED. Ask an AI assistant to restyle them if you like.

Style: white surface, IE ocean blue for the main series, IE red for the second one. Shape as well as
colour carries meaning (filled dot = stable, open dot = unstable, arrow direction = flow), so nothing
depends on colour alone.
"""

from __future__ import annotations

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

OCEAN = "#000066"
RED = "#E2000F"
GREY = "#888A8C"
INK = "#0F0F0F"
SOFT = "#E5E6E7"


def _style(ax, xlabel, ylabel, title=None):
    ax.set_xlabel(xlabel, color=INK)
    ax.set_ylabel(ylabel, color=INK)
    if title:
        ax.set_title(title, loc="left", fontsize=11, color=INK)
    ax.grid(True, color=SOFT, lw=0.8)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(GREY)
    ax.tick_params(colors=INK)


def _markers(ax, stable, unstable):
    if stable is not None and len(stable):
        ax.scatter(stable, np.zeros(len(stable)), s=70, color=OCEAN, zorder=4)
    if unstable is not None and len(unstable):
        ax.scatter(unstable, np.zeros(len(unstable)), s=70, facecolor="white", edgecolor=RED, linewidth=2, zorder=4)


def rate(x, f, x0, stable=None, unstable=None):
    """dx/dt against x with arrows on the axis showing where the population moves."""
    fig, ax = plt.subplots(figsize=(7, 3.6))
    ax.plot(x, f, color=OCEAN, lw=2)
    ax.axhline(0, color=GREY, lw=1)
    span = float(x[-1] - x[0])
    for xs in np.linspace(x[0] + 0.03 * span, x[-1] - 0.03 * span, 24):
        fv = float(np.interp(xs, x, f))
        d = 0.018 * span * (1 if fv > 0 else -1)
        ax.annotate("", xy=(xs + d, 0), xytext=(xs - d, 0), arrowprops={"arrowstyle": "-|>", "color": OCEAN if fv > 0 else RED, "lw": 1.6}, zorder=3)
    _markers(ax, stable, unstable)
    ax.axvline(x0, color=GREY, lw=1.2, ls="--")
    ax.annotate("x0", (x0, ax.get_ylim()[1]), color=INK, textcoords="offset points", xytext=(4, -12), fontsize=9)
    for xs in (stable if stable is not None else []):
        ax.annotate(f"{xs:.2f}", (xs, 0), color=INK, textcoords="offset points", xytext=(0, -17), ha="center", fontsize=9)
    for xs in (unstable if unstable is not None else []):
        ax.annotate(f"{xs:.2f}", (xs, 0), color=INK, textcoords="offset points", xytext=(0, 10), ha="center", fontsize=9)
    _style(ax, "budworm population x", "dx/dt", "Rate plot (blue arrow: grows, red arrow: shrinks)")
    fig.tight_layout()
    return fig


def series(t, x, stable=None, unstable=None, title="Time series", bands=None):
    """Population against time. `bands` = list of (t_from, t_to, label) shaded phases."""
    fig, ax = plt.subplots(figsize=(7, 3.6))
    for xs in (stable if stable is not None else []):
        ax.axhline(xs, color=OCEAN, lw=0.9, alpha=0.35)
    for xs in (unstable if unstable is not None else []):
        ax.axhline(xs, color=RED, lw=0.9, ls="--", alpha=0.6)
    for i, (a, b, label) in enumerate(bands or []):
        ax.axvspan(a, b, color=SOFT if i % 2 == 0 else "white", alpha=0.7, lw=0)
        ax.annotate(label, ((a + b) / 2, ax.get_ylim()[1]), ha="center", va="top", fontsize=9, color=INK)
    ax.plot(t, x, color=OCEAN, lw=2)
    ax.set_ylim(min(0.0, float(np.min(x)) * 1.1), None)
    ax.annotate(f"x = {x[-1]:.2f}", (t[-1], x[-1]), color=INK, textcoords="offset points", xytext=(-4, 8), ha="right", fontsize=10)
    _style(ax, "time", "budworm population x", title)
    fig.tight_layout()
    return fig


def fan(trajectories, stable=None, unstable=None):
    """Several starting populations at once. trajectories = list of (t, x)."""
    fig, ax = plt.subplots(figsize=(7, 3.6))
    for xs in (stable if stable is not None else []):
        ax.axhline(xs, color=OCEAN, lw=0.9, alpha=0.35)
    for xs in (unstable if unstable is not None else []):
        ax.axhline(xs, color=RED, lw=1.2, ls="--", alpha=0.7)
    for t, x in trajectories:
        ax.plot(t, x, color=OCEAN, lw=1.4, alpha=0.8)
    ax.set_ylim(bottom=0)
    _style(ax, "time", "budworm population x", "A fan of starting populations (dashed red: the threshold)")
    fig.tight_layout()
    return fig


def solvers(ref_t, ref_x, curves, title):
    """Reference solution (grey) against other solvers. curves = list of (name, t, x, color, marker)."""
    fig, ax = plt.subplots(figsize=(7, 3.6))
    ax.plot(ref_t, ref_x, color=GREY, lw=5, alpha=0.4, label="reference (DOP853, rtol 1e-12)")
    for name, t, x, color, marker in curves:
        ax.plot(t, x, color=color, lw=1.8, marker=marker, ms=4, label=name)
    top = float(np.max(ref_x))
    ys = [np.asarray(c[2], dtype=float) for c in curves]
    ymin = min([0.0] + [float(np.min(y)) * 1.1 for y in ys])
    ymax = min(max([top * 1.3, 1.0] + [float(np.max(y)) * 1.05 for y in ys]), 3 * top)
    ax.set_ylim(ymin, ymax)
    ax.axhline(0, color=GREY, lw=0.8)
    ax.legend(loc="best", frameon=False, fontsize=9)
    _style(ax, "time", "budworm population x", title)
    fig.tight_layout()
    return fig


def convergence(steps, err_euler, err_rk4):
    """Error at the final time against step size, log-log, with slope guides."""
    steps, err_euler, err_rk4 = (np.asarray(v, dtype=float) for v in (steps, err_euler, err_rk4))
    fig, ax = plt.subplots(figsize=(7, 3.6))
    ax.loglog(steps, err_euler, color=RED, marker="o", lw=2, ms=5, label="Euler")
    ax.loglog(steps, err_rk4, color=OCEAN, marker="s", lw=2, ms=5, label="RK4")
    i = int(np.argmax(steps))
    ax.loglog(steps, err_euler[i] * (steps / steps[i]) ** 1, color=RED, lw=1, ls="--", alpha=0.6, label="slope 1")
    ax.loglog(steps, err_rk4[i] * (steps / steps[i]) ** 4, color=OCEAN, lw=1, ls="--", alpha=0.6, label="slope 4")
    ax.legend(frameon=False, fontsize=9)
    _style(ax, "step size h", "error at final time", "The order of a method is the slope")
    fig.tight_layout()
    return fig


def hysteresis(k_up, x_up, k_down, x_down, r):
    fig, ax = plt.subplots(figsize=(7, 3.6))
    ax.plot(k_down, x_down, color=RED, lw=2.4, ls="--", label="k decreasing")
    ax.plot(k_up, x_up, color=OCEAN, lw=2, label="k increasing")
    i = int(np.argmax(np.diff(x_up))) + 1
    j = int(np.argmin(np.diff(x_down))) + 1
    top = float(max(np.max(x_up), np.max(x_down)))
    arrow = {"arrowstyle": "-", "color": GREY, "lw": 0.8}
    ax.annotate(f"jump up at k = {k_up[i]:.1f}", (k_up[i], 0.5 * (x_up[i] + x_up[i - 1])), xytext=(k_up[i] - 3.2, 0.8 * top), color=INK, fontsize=9, arrowprops=arrow)
    ax.annotate(f"jump down at k = {k_down[j]:.1f}", (k_down[j], 0.5 * (x_down[j] + x_down[j - 1])), xytext=(k_down[j] + 0.9, 0.25 * top), color=INK, fontsize=9, arrowprops=arrow)
    ax.set_ylim(bottom=0)
    ax.legend(loc="upper left", frameon=False, fontsize=9)
    _style(ax, "carrying capacity k", "population reached", f"Hysteresis at r = {r:g}: the two paths differ")
    fig.tight_layout()
    return fig
