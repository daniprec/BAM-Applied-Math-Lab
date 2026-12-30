"""Smoke test: the dashboard starts and every page renders, whatever state your code is in.

You do not need to read this file. It is here so that a broken dashboard is caught before class.
"""

import os
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent


@pytest.mark.timeout(180)
def test_dashboard_pages_render_without_exceptions():
    from streamlit.testing.v1 import AppTest

    os.environ.setdefault("MPLBACKEND", "Agg")
    home = AppTest.from_file(str(ROOT / "app.py"), default_timeout=150).run()
    assert not home.exception, home.exception
    sys.path.insert(0, str(ROOT))
    from dashboard.steps import SESSIONS

    for session in SESSIONS:
        script = f"import sys\nsys.path.insert(0, {str(ROOT)!r})\nfrom dashboard import session{session:02d}\nsession{session:02d}.render()"
        page = AppTest.from_string(script, default_timeout=150).run()
        assert not page.exception, page.exception
