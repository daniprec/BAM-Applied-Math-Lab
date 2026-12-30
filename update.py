"""Get the latest laboratories. PROVIDED.

    uv run python update.py

What it does:
* downloads the latest version of the course folder from GitHub;
* adds the files of any new laboratory (`labs/labNN.py`) if you do not have them yet;
* replaces the provided files (the dashboard, the tests, the configuration) with the new versions;
* NEVER overwrites a lab file you already have: your code is safe.

Before replacing a provided file that you changed (for example to restyle the dashboard), it saves your
version in `.update_backup/`.
"""

from __future__ import annotations

import filecmp
import os
import shutil
import sys
import tempfile
import time
import urllib.request
import zipfile
from pathlib import Path

URL = os.environ.get("UPDATE_URL", "https://github.com/daniprec/BAM-Applied-Math-Lab/archive/refs/heads/main.zip")
HERE = Path(__file__).resolve().parent
PROVIDED = ["app.py", "update.py", "pytest.ini", "requirements.txt", "check_setup.py", "dashboard", "tests", ".streamlit"]


def main() -> int:
    print(f"Downloading {URL} ...")
    with tempfile.TemporaryDirectory() as tmp:
        archive = Path(tmp) / "course.zip"
        try:
            with urllib.request.urlopen(URL, timeout=60) as response, open(archive, "wb") as fh:
                shutil.copyfileobj(response, fh)
        except Exception as exc:  # noqa: BLE001
            print(f"Could not download: {exc}\nCheck your internet connection and try again. Nothing was changed.")
            return 1
        with zipfile.ZipFile(archive) as zf:
            zf.extractall(tmp)
        roots = [p for p in Path(tmp).iterdir() if p.is_dir()]
        new = roots[0]
        backup = HERE / ".update_backup" / time.strftime("%Y%m%d-%H%M%S")
        changed, added, kept = [], [], []

        def put(src: Path, dst: Path) -> None:
            if dst.exists() and not filecmp.cmp(src, dst, shallow=False):
                (backup / dst.relative_to(HERE)).parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(dst, backup / dst.relative_to(HERE))
                changed.append(str(dst.relative_to(HERE)))
            elif not dst.exists():
                added.append(str(dst.relative_to(HERE)))
            dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(src, dst)

        for name in PROVIDED:
            src = new / name
            if not src.exists():
                continue
            if src.is_dir():
                for f in src.rglob("*"):
                    if f.is_file() and "__pycache__" not in f.parts:
                        put(f, HERE / f.relative_to(new))
            else:
                put(src, HERE / name)
        for f in (new / "labs").glob("lab*.py"):
            dst = HERE / "labs" / f.name
            if dst.exists():
                kept.append(f.name)
            else:
                dst.parent.mkdir(exist_ok=True)
                shutil.copy2(f, dst)
                added.append(f"labs/{f.name}")
    print(f"\nNew files: {len(added)}")
    for a in added:
        print("  +", a)
    print(f"Updated provided files: {len(changed)}")
    for c in changed:
        print("  ~", c)
    if changed:
        print(f"  (your previous versions are in {backup.relative_to(HERE)})")
    if kept:
        print("Your own lab files were not touched:", ", ".join(kept))
    if "requirements.txt" in changed:
        print("\nThe package list changed. Run once:\n  uv pip install --python .venv -r requirements.txt")
    print("\nDone. Start the dashboard with: uv run streamlit run app.py")
    return 0


if __name__ == "__main__":
    sys.exit(main())
