"""Test configuration. PROVIDED.

Two jobs:
1. A step you have not written yet (it raises NotImplementedError) is reported as SKIPPED with
   the message "Complete step N", not as a failure.
2. A small report file that the dashboard reads to show the status of each step.
"""

from __future__ import annotations

import json
import os

import pytest

_results: list[dict] = []


@pytest.hookimpl(hookwrapper=True)
def pytest_runtest_makereport(item, call):
    outcome = yield
    report = outcome.get_result()
    if call.when != "call" and not (call.when == "setup" and report.outcome != "passed"):
        return
    if call.excinfo is not None and call.excinfo.errisinstance(NotImplementedError):
        report.outcome = "skipped"
        report.longrepr = (str(item.path), (item.reportinfo()[1] or 0), f"Complete {call.excinfo.value}")
    if call.when == "call" or report.outcome != "passed":
        marker = item.get_closest_marker("step")
        message = ""
        if report.outcome == "failed" and call.excinfo is not None:
            message = str(call.excinfo.value).split("\n")[0][:300]
            if "Timeout" in message or "timeout" in message.lower():
                message = "TIMEOUT: this test took more than 20 seconds. Your code may loop forever (a NaN in your model can do that)"
        if report.outcome == "skipped":
            message = str(report.longrepr[2]) if isinstance(report.longrepr, tuple) else ""
        _results.append(
            {
                "test": item.name,
                "file": item.path.name,
                "step": marker.args[0] if marker else None,
                "outcome": report.outcome,
                "message": message,
            }
        )


def pytest_collectreport(report):
    if report.failed:
        _results.append({"test": report.nodeid, "file": report.nodeid, "step": None, "outcome": "error",
                         "message": str(report.longrepr).strip().split("\n")[-1][:300]})


def pytest_sessionfinish(session, exitstatus):
    path = os.environ.get("LAB_REPORT")
    if path:
        with open(path, "w", encoding="utf-8") as fh:
            json.dump(_results, fh)
