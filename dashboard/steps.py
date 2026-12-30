"""Which labs exist, and what their steps are. PROVIDED.

A new laboratory adds one entry here, one page in `dashboard/`, one file in `labs/` and one in `tests/`.
"""

from __future__ import annotations

SESSIONS = {
    3: {
        "title": "Numerical tools for one-dimensional models",
        "subtitle": "The spruce budworm, solve_ivp, and your own solver",
        "module": "labs.lab03",
        "file": "labs/lab03.py",
        "tests": "tests/test_lab03.py",
        "steps": {
            1: "The budworm model in code",
            2: "Find the equilibria",
            3: "Evolve with solve_ivp",
            4: "Euler's method",
            5: "Measure the order of a method",
            6: "Stretch: hysteresis sweep",
        },
        "stretch": [6],
    },
}
