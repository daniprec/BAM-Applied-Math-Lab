"""The course dashboard. PROVIDED: you do not need to edit this file.

    uv run streamlit run app.py

It runs the code you write in the `labs/` folder. Each laboratory is a page.
"""

import streamlit as st

from dashboard import home, session03
from dashboard.steps import SESSIONS

st.set_page_config(page_title="Mathematical Modelling lab", layout="wide", page_icon=":material/functions:")

pages = {3: st.Page(session03.render, title="Session 3: 1D models", url_path="session-3", icon=":material/show_chart:")}
home_page = st.Page(home.render, title="Your progress", url_path="home", icon=":material/home:", default=True)
st.session_state["_pages"] = pages
st.navigation([home_page, *[pages[s] for s in SESSIONS]]).run()
