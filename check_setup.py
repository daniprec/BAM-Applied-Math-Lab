"""Check that your computer is ready for Mathematical Modeling.

Run it from the course folder:

    uv run python check_setup.py

It takes a few seconds. It prints one line per check. If everything passes it
says SETUP OK and saves a small picture, setup_check.png. If something fails,
read the line that says FAIL: it tells you what to do. If you need help, copy
the block at the end and send it to the instructors.
"""

from __future__ import annotations

import importlib.metadata as md
import os
import platform
import shutil
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
SUPPORTED = ((3, 11), (3, 13))  # inclusive range of Python versions validated for the course
failures: list[str] = []
warnings: list[str] = []
log: list[str] = []


def say(status: str, text: str, fix: str | None = None) -> None:
    line = f"[{status:^4}] {text}"
    print(line)
    log.append(line)
    if fix:
        print(f"        -> {fix}")
    if status == "FAIL":
        failures.append(text)
    elif status == "WARN":
        warnings.append(text)


def pinned() -> dict[str, str]:
    pins = {}
    path = HERE / "requirements.txt"
    if path.exists():
        for raw in path.read_text(encoding="utf-8").splitlines():
            raw = raw.split("#")[0].strip()
            if "==" in raw:
                name, version = raw.split("==")
                pins[name.strip().lower()] = version.strip()
    return pins


# ---------------------------------------------------------------------------
print("Mathematical Modeling: setup check\n")

# Python version and environment
v = sys.version_info
if SUPPORTED[0] <= (v.major, v.minor) <= SUPPORTED[1]:
    say("PASS", f"Python {v.major}.{v.minor}.{v.micro}")
else:
    say("FAIL", f"Python {v.major}.{v.minor}.{v.micro} is not supported (use 3.11 to 3.13)",
        "Do not install Python yourself. Follow SETUP.md: uv installs the right one.")

in_venv = sys.prefix != getattr(sys, "base_prefix", sys.prefix)
if in_venv and Path(sys.prefix).name == ".venv":
    say("PASS", "You are using the course environment (.venv)")
elif in_venv:
    say("WARN", f"You are using another environment: {sys.prefix}",
        "Run this with: uv run python check_setup.py  (from the course folder). If your prompt shows (base), type: conda deactivate")
else:
    say("FAIL", f"This Python is not the course environment: {sys.executable}",
        "Run: uv run python check_setup.py  (from the course folder). If your prompt shows (base), type: conda deactivate")

# Packages and versions
pins = pinned()
for name in ("numpy", "scipy", "matplotlib", "networkx", "pandas", "pillow", "streamlit", "ipykernel", "pytest", "pytest-timeout"):
    try:
        have = md.version(name)
    except md.PackageNotFoundError:
        say("FAIL", f"{name} is not installed",
            "Run the install command of SETUP.md again: uv pip install --python .venv -r requirements.txt")
        continue
    want = pins.get(name)
    if want and have != want:
        say("WARN", f"{name} {have} (course version is {want})",
            "Usually harmless. To match exactly, run the install command of SETUP.md again.")
    else:
        say("PASS", f"{name} {have}")

# The streamlit command is where the dashboards start
exe = "streamlit.exe" if os.name == "nt" else "streamlit"
cmd = Path(sys.executable).parent / exe
if cmd.exists() or shutil.which("streamlit"):
    say("PASS", "streamlit command found")
else:
    say("FAIL", "streamlit command not found", "Run the install command of SETUP.md again.")

# A real computation and a real picture
try:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np
    from scipy.integrate import solve_ivp

    sol = solve_ivp(lambda t, y: 0.8 * y * (1 - y / 5.0), (0, 20), [0.1], t_eval=np.linspace(0, 20, 200), rtol=1e-8, atol=1e-10)
    exact = 5.0 / (1 + (5.0 / 0.1 - 1) * np.exp(-0.8 * sol.t))
    err = float(np.max(np.abs(sol.y[0] - exact)))
    if err < 1e-5:
        say("PASS", f"solve_ivp reproduces the logistic solution (error {err:.1e})")
    else:
        say("FAIL", f"solve_ivp error is too large ({err:.1e})", "Send the report below to the instructors.")
    fig, ax = plt.subplots(figsize=(5, 3))
    ax.plot(sol.t, sol.y[0], lw=2, label="solve_ivp")
    ax.plot(sol.t, exact, "k--", lw=1, label="exact")
    ax.set_xlabel("time")
    ax.set_ylabel("population")
    ax.set_title("Logistic growth: setup check")
    ax.legend()
    fig.tight_layout()
    out = HERE / "setup_check.png"
    fig.savefig(out, dpi=110)
    plt.close(fig)
    say("PASS", f"Picture saved: {out.name} (open it: a curve rising from 0.1 to 5)")
except Exception as exc:  # noqa: BLE001
    say("FAIL", f"Computation or plot failed ({type(exc).__name__}: {exc})", "Send the report below to the instructors.")

# ---------------------------------------------------------------------------
print()
if failures:
    print(f"NOT READY: {len(failures)} problem(s). Fix the FAIL lines above, then run this again.")
else:
    print("SETUP OK. You are ready for the course." + (f" ({len(warnings)} warning(s), usually harmless.)" if warnings else ""))

print("\n--- Copy from here if you need help ---")
print(f"os: {platform.system()} {platform.release()} {platform.machine()} ({platform.version()[:60]})")
print(f"python: {sys.version.split()[0]} at {sys.executable}")
print(f"folder: {HERE}")
print("\n".join(log))
print("--- until here ---")
sys.exit(1 if failures else 0)
