"""PROVIDED plotting helpers for the Session 3 lab. You do not need to edit this file.

Every function takes arrays and returns a Matplotlib figure. Style choices:
white surface, IE ocean blue for the main series, IE red for the second one, and
shape as well as colour for stability (filled circle = stable, open circle = unstable),
so nothing is carried by colour alone. Ask an AI assistant to restyle it if you want.
"""

from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np

OCEAN = "#000066"
RED = "#E2000F"
GREY = "#888A8C"
INK = "#0F0F0F"


def _style(ax, xlabel, ylabel, title=None):
    ax.set_xlabel(xlabel, color=INK)
    ax.set_ylabel(ylabel, color=INK)
    if title:
        ax.set_title(title, loc="left", fontsize=11, color=INK)
    ax.grid(True, color="#E5E6E7", lw=0.8)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(GREY)
    ax.tick_params(colors=INK)


def plot_solvers(t_ref, x_ref, t_euler, x_euler, t_rk4, x_rk4, h):
    """Reference solve_ivp solution of the budworm against your Euler and RK4."""
    fig, ax = plt.subplots(figsize=(7, 3.6))
    ax.plot(t_ref, x_ref, color=GREY, lw=4, alpha=0.45)
    ax.plot(t_euler, x_euler, color=RED, lw=2, marker="o", ms=4)
    ax.plot(t_rk4, x_rk4, color=OCEAN, lw=2, marker="s", ms=4)
    top = max(float(np.max(x_ref)), 1e-9)
    ax.set_ylim(min(0.0, float(np.min(x_euler)) * 1.1), min(float(np.max(x_euler)) * 1.1, 3 * top) + 1e-9)
    ax.axhline(0, color=GREY, lw=0.8)
    i = len(t_euler) // 2
    ax.annotate("Euler", (t_euler[i], x_euler[i]), color=RED, textcoords="offset points", xytext=(6, 8), fontsize=10)
    j = len(t_rk4) // 3
    ax.annotate("RK4", (t_rk4[j], x_rk4[j]), color=OCEAN, textcoords="offset points", xytext=(8, -14), fontsize=10)
    ax.annotate("solve_ivp (grey)", (t_ref[-1], top), ha="right", va="top", color=INK, fontsize=9)
    _style(ax, "time", "budworm population x", f"Same model, three solvers, step h = {h:g}")
    fig.tight_layout()
    return fig


def plot_convergence(steps, err_euler, err_rk4):
    """Error at the final time against step size, log-log, with slope-1 and slope-4 guides."""
    steps, err_euler, err_rk4 = (np.asarray(v, dtype=float) for v in (steps, err_euler, err_rk4))
    fig, ax = plt.subplots(figsize=(7, 3.6))
    ax.loglog(steps, err_euler, color=RED, marker="o", lw=2, ms=5)
    ax.loglog(steps, err_rk4, color=OCEAN, marker="s", lw=2, ms=5)
    i = int(np.argmax(steps))  # anchor the slope guides at the largest step
    ax.loglog(steps, err_euler[i] * (steps / steps[i]) ** 1, color=RED, lw=1, ls="--", alpha=0.6)
    ax.loglog(steps, err_rk4[i] * (steps / steps[i]) ** 4, color=OCEAN, lw=1, ls="--", alpha=0.6)
    ax.annotate("Euler (dashed guide: slope 1)", (steps[i], err_euler[i]), color=INK, textcoords="offset points", xytext=(0, 10), ha="right", fontsize=9)
    ax.annotate("RK4 (dashed guide: slope 4)", (steps[i], err_rk4[i]), color=INK, textcoords="offset points", xytext=(0, 10), ha="right", fontsize=9)
    ax.set_xlim(steps.min() * 0.8, steps.max() * 1.25)
    _style(ax, "step size h", "error at final time", "The order of a method is the slope")
    fig.tight_layout()
    return fig


def plot_rate(x, f, x_now, stable, unstable):
    """dx/dt against x. `f` comes from YOUR spruce_budworm. Equilibria from YOUR find_equilibria."""
    fig, ax = plt.subplots(figsize=(7, 3.4))
    ax.plot(x, f, color=OCEAN, lw=2)
    ax.axhline(0, color=GREY, lw=1)
    if len(stable):
        ax.scatter(stable, np.zeros(len(stable)), s=70, color=OCEAN, zorder=3)
    if len(unstable):
        ax.scatter(unstable, np.zeros(len(unstable)), s=70, facecolor="white", edgecolor=RED, linewidth=2, zorder=3)
    if x_now is not None:
        ax.axvline(x_now, color=GREY, lw=1.2, ls="--")
        ax.annotate("now", (x_now, ax.get_ylim()[1]), color=INK, textcoords="offset points", xytext=(4, -12), fontsize=9)
    for xs in stable:
        ax.annotate(f"{xs:.2f}", (xs, 0), color=INK, textcoords="offset points", xytext=(0, -16), ha="center", fontsize=9)
    for xs in unstable:
        ax.annotate(f"{xs:.2f}", (xs, 0), color=INK, textcoords="offset points", xytext=(0, 9), ha="center", fontsize=9)
    _style(ax, "budworm population x", "dx/dt", "Rate plot: filled = stable, open = unstable")
    fig.tight_layout()
    return fig


def plot_series(t, x, stable, unstable):
    """Population against time, with the equilibria as faint horizontal guides."""
    fig, ax = plt.subplots(figsize=(7, 3.4))
    for xs in stable:
        ax.axhline(xs, color=OCEAN, lw=0.9, ls="-", alpha=0.35)
    for xs in unstable:
        ax.axhline(xs, color=RED, lw=0.9, ls="--", alpha=0.6)
    ax.plot(t, x, color=OCEAN, lw=2)
    ax.set_ylim(bottom=0)
    ax.annotate(f"x = {x[-1]:.2f}", (t[-1], x[-1]), color=INK, textcoords="offset points", xytext=(-4, 8), ha="right", fontsize=10)
    _style(ax, "time", "budworm population x", "Time series (lines: equilibria, dashed = unstable)")
    fig.tight_layout()
    return fig


def plot_hysteresis(k_up, x_up, k_down, x_down, r):
    """Final population against k for the upward and the downward sweep."""
    fig, ax = plt.subplots(figsize=(7, 3.6))
    ax.plot(k_down, x_down, color=RED, lw=2.4, ls="--", label="k decreasing")
    ax.plot(k_up, x_up, color=OCEAN, lw=2, label="k increasing")
    i = int(np.argmax(np.diff(x_up))) + 1
    j = int(np.argmin(np.diff(x_down))) + 1
    top = float(max(np.max(x_up), np.max(x_down)))
    arrow = {"arrowstyle": "-", "color": GREY, "lw": 0.8}
    ax.annotate(f"jump up at k = {k_up[i]:.1f}", (k_up[i], 0.5 * (x_up[i] + x_up[i - 1])), xytext=(k_up[i] - 3.2, 0.8 * top),
                color=INK, fontsize=9, arrowprops=arrow)
    ax.annotate(f"jump down at k = {k_down[j]:.1f}", (k_down[j], 0.5 * (x_down[j] + x_down[j - 1])), xytext=(k_down[j] + 0.9, 0.25 * top),
                color=INK, fontsize=9, arrowprops=arrow)
    ax.set_ylim(bottom=0)
    ax.legend(loc="upper left", frameon=False, fontsize=9)
    _style(ax, "carrying capacity k", "population reached", f"Hysteresis at r = {r:g}: the two paths differ")
    fig.tight_layout()
    return fig
