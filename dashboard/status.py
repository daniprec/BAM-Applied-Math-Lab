"""Run the tests and turn the result into one status per step. PROVIDED.

The dashboard and `uv run pytest` use the same tests, so they always agree.
"""

from __future__ import annotations

import importlib
import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path

import streamlit as st

from dashboard.steps import SESSIONS

ROOT = Path(__file__).resolve().parent.parent


def _stamp(session: int) -> float:
    cfg = SESSIONS[session]
    files = [ROOT / cfg["file"], ROOT / cfg["tests"], *(ROOT / "dashboard").glob("reference.py")]
    return max((f.stat().st_mtime for f in files if f.exists()), default=0.0)


@st.cache_data(show_spinner="Running your tests...", max_entries=8)
def _run_tests(session: int, stamp: float) -> list[dict]:
    cfg = SESSIONS[session]
    with tempfile.TemporaryDirectory() as tmp:
        report = os.path.join(tmp, "report.json")
        env = {**os.environ, "LAB_REPORT": report, "PYTHONDONTWRITEBYTECODE": "1"}
        try:
            proc = subprocess.run(
                [sys.executable, "-m", "pytest", cfg["tests"], "-q", "-p", "no:cacheprovider"],
                cwd=ROOT, env=env, capture_output=True, text=True, timeout=150,
            )
        except subprocess.TimeoutExpired:
            return [{"test": "pytest", "file": cfg["tests"], "step": None, "outcome": "error",
                     "message": "The tests did not finish: your code may loop forever. Look at the last function you wrote."}]
        if os.path.exists(report):
            return json.loads(Path(report).read_text(encoding="utf-8"))
    return [{"test": "pytest", "file": cfg["tests"], "step": None, "outcome": "error",
             "message": (proc.stdout + proc.stderr).strip().split("\n")[-1][:300]}]


class Status:
    """Status of every step of one lab: 'pass', 'fail', 'hang', 'todo' or 'error'."""

    def __init__(self, session: int):
        self.session = session
        self.results = _run_tests(session, _stamp(session))
        self.error = next((r["message"] for r in self.results if r["outcome"] == "error"), None)

    def state(self, step: int) -> str:
        if self.error:
            return "error"
        rs = [r for r in self.results if r["step"] == step]
        if not rs:
            return "todo"
        if any(r["outcome"] == "failed" and r["message"].startswith("TIMEOUT") for r in rs):
            return "hang"
        if any(r["outcome"] == "failed" for r in rs):
            return "fail"
        if any(r["outcome"] == "skipped" for r in rs):
            return "todo"
        return "pass"

    def message(self, step: int) -> str:
        for r in self.results:
            if r["step"] == step and r["outcome"] in ("failed", "skipped") and r["message"]:
                return r["message"]
        return ""

    def counts(self) -> dict:
        out = {"pass": 0, "fail": 0, "todo": 0}
        for r in self.results:
            if r["outcome"] == "passed":
                out["pass"] += 1
            elif r["outcome"] == "failed":
                out["fail"] += 1
            elif r["outcome"] == "skipped":
                out["todo"] += 1
        return out


def load_lab(session: int):
    """Import (and re-import) the student's file. Returns (module, error message or None)."""
    name = SESSIONS[session]["module"]
    try:
        module = importlib.import_module(name)
        return importlib.reload(module), None
    except Exception as exc:  # syntax error, missing import...
        line = getattr(exc, "lineno", None)
        where = f" (line {line})" if line else ""
        return None, f"{type(exc).__name__}: {exc}{where}"
