"""Home page: every lab, every step, one badge each. PROVIDED."""

from __future__ import annotations

import streamlit as st

from dashboard.status import Status
from dashboard.steps import SESSIONS
from dashboard.ui import strip


def render() -> None:
    st.title("Mathematical Modelling: your laboratory")
    st.markdown(
        "One dashboard for the whole course. Each laboratory adds a page on the left. "
        "It runs **your** code from the `labs/` folder, so you watch it grow session after session. "
        "Steps you have not written yet are marked *to do*, and nothing breaks."
    )
    for session, cfg in SESSIONS.items():
        status = Status(session)
        with st.container(border=True):
            st.subheader(f"Session {session}: {cfg['title']}")
            st.caption(f"{cfg['subtitle']}. Your file: `{cfg['file']}`. Tests: `{cfg['tests']}`.")
            if status.error:
                st.error(f"Your file has an error: {status.error}", icon=":material/error:")
            strip(status, list(cfg["steps"]))
            c = status.counts()
            st.markdown(f"Tests: **{c['pass']}** passed, **{c['todo']}** waiting for you, **{c['fail']}** failing.")
            page = st.session_state.get("_pages", {}).get(session)
            if page is not None:
                st.page_link(page, label="Open this lab", icon=":material/arrow_forward:")
    with st.expander("How to work"):
        st.markdown(
            "1. Open `labs/lab03.py`, read the step, write the code, save.\n"
            "2. This page and the lab page update by themselves.\n"
            "3. In a terminal, `uv run pytest` runs the same tests with more detail.\n"
            "4. When a new lab is released, run `uv run python update.py`. It adds the new files and never touches your own code."
        )
