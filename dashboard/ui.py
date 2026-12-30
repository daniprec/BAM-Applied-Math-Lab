"""Small building blocks shared by every lab page. PROVIDED.

The rule of the dashboard: nothing ever crashes. A step you have not written shows
"Complete step N to ..."; a step that fails its tests shows what failed and still draws; an
exception in your code is shown in plain words.
"""

from __future__ import annotations

import os
import traceback
from typing import Callable

import streamlit as st

from dashboard.steps import SESSIONS

BADGE = {
    "pass": ("passed", "green", ":material/check:"),
    "fail": ("check the tests", "orange", ":material/warning:"),
    "hang": ("stuck?", "red", ":material/hourglass_top:"),
    "todo": ("to do", "gray", ":material/edit:"),
    "error": ("file error", "red", ":material/error:"),
}


def strip(status, steps) -> None:
    """One badge per step."""
    cfg = SESSIONS[status.session]
    cols = st.columns(len(steps))
    for col, n in zip(cols, steps):
        label, color, icon = BADGE[status.state(n)]
        with col:
            st.badge(f"Step {n} · {label}", color=color, icon=icon)
            st.caption(cfg["steps"][n])


def _where(exc: BaseException) -> str:
    for frame in reversed(traceback.extract_tb(exc.__traceback__)):
        if os.sep + "labs" + os.sep in frame.filename:
            return f" (line {frame.lineno} of {os.path.basename(frame.filename)})"
    return ""


def panel(status, needs: list[int], goal: str, draw: Callable[[], None]) -> bool:
    """Draw something that needs some steps. Returns True if it was drawn."""
    cfg = SESSIONS[status.session]
    if status.error:
        st.error(f"Your file has an error, so nothing can be drawn: {status.error}")
        return False
    hung = [n for n in needs if status.state(n) == "hang"]
    if hung:
        st.error(
            f"Step {hung[0]} ({cfg['steps'][hung[0]]}) took too long in the tests, so the dashboard does not run it. "
            "Your code may loop forever: a NaN or an infinity in your model makes solve_ivp take tinier and tinier steps. Fix it and save.",
            icon=":material/hourglass_top:",
        )
        return False
    todo = [n for n in needs if status.state(n) == "todo"]
    if todo:
        names = ", ".join(f"Step {n} ({cfg['steps'][n]})" for n in todo)
        st.info(f"Complete {names} to {goal}.", icon=":material/lock:")
        return False
    for n in needs:
        if status.state(n) == "fail":
            msg = status.message(n)
            st.warning(
                f"Step {n} does not pass its tests yet" + (f": {msg}" if msg else "") + ". Run `uv run pytest` for details. The picture below shows what your code does now.",
                icon=":material/warning:",
            )
    try:
        draw()
    except NotImplementedError as exc:
        st.info(f"Complete {exc} to {goal}.", icon=":material/lock:")
        return False
    except Exception as exc:  # your code crashed
        st.error(f"Your code raised {type(exc).__name__}: {exc}{_where(exc)}", icon=":material/error:")
        return False
    return True


def predict(key: str, question: str, options: list[str], truth: str, explanation: str) -> None:
    """A prediction card: choose, reveal, compare. Makes the PREDICT step of the workflow visible."""
    with st.container(border=True):
        st.markdown(f"**Predict.** {question}")
        choice = st.radio("Your prediction", options, index=None, key=f"{key}_choice", label_visibility="collapsed")
        if st.button("Reveal", key=f"{key}_reveal", disabled=choice is None):
            st.session_state[f"{key}_shown"] = True
        if st.session_state.get(f"{key}_shown") and choice is not None:
            if choice == truth:
                st.success(f"Yes: {truth}. {explanation}")
            else:
                st.error(f"Not quite. The answer is: {truth}. {explanation}")


def number_challenge(key: str, question: str, truth: float, tol: float, explanation: str, step: float = 0.01) -> None:
    with st.container(border=True):
        st.markdown(f"**Challenge.** {question}")
        value = st.number_input("Your answer", value=None, step=step, format="%.3f", key=f"{key}_value", label_visibility="collapsed")
        if st.button("Check", key=f"{key}_check", disabled=value is None) and value is not None:
            st.session_state[f"{key}_shown"] = True
        if st.session_state.get(f"{key}_shown") and value is not None:
            if abs(value - truth) <= tol:
                st.success(f"Yes: about {truth:.3f}. {explanation}")
            else:
                st.error(f"Not yet (you said {value:.3f}). Move the sliders again and read the equilibria.")
