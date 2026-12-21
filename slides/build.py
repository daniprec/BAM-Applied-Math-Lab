"""Build a lecture deck: animated HTML (local only) and a page-per-slide PDF (committed, linked from the website).

    python build.py session01                      # final render (1080p30) -> HTML + PDF
    python build.py session01 -q draft --no-animations   # fast layout check
    python build.py session01 --pdf-only           # PDF again from the last render
    python build.py session01 --section intro      # re-render one section, keep the rest

Outputs
    build/<deck>/<deck>.html   animated, self-contained, offline (git-ignored; keep it local)
    pdf/<deck>.pdf             final frame of every PAGE only, never the in-between clicks (committed)

Run it from this folder (slides/manim) with the course environment (manim 0.19, manim-slides 5.7).
"""
from __future__ import annotations
import argparse, json, os, shutil, subprocess, sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent


def env():
    e = dict(os.environ)
    e["IESLIDES_ASSETS"] = str(ROOT / "assets")
    e["PYTHONPATH"] = os.pathsep.join([str(ROOT), e.get("PYTHONPATH", "")])
    e["PYTHONIOENCODING"] = "utf-8"
    return e


def render(a):
    cmd = [sys.executable, "-c", "from ieslides.cli import main; main()", "build", a.deck, "-q", a.quality]
    if a.no_animations: cmd.append("--no-animations")
    if a.clean: cmd.append("--clean")
    if a.jobs: cmd += ["-j", str(a.jobs)]
    for s in a.section or []: cmd += ["--section", s]
    return subprocess.run(cmd, cwd=ROOT, env=env()).returncode


def pages(build: Path):
    """(scene, slide index, page number) for the last click of every page, in deck order."""
    out, expected = [], 1
    for sc in json.loads((build / "scenes.json").read_text()):
        meta = json.loads((build / "pages" / f"{sc}.json").read_text(encoding="utf-8"))
        n_slides = len(json.loads((build / "slides" / f"{sc}.json").read_text())["slides"])
        if meta["first_page"] != expected:
            print(f"WARNING {sc}: first_page = {meta['first_page']}, but the previous scenes end at page {expected - 1}")
        for k, idx in enumerate(meta["pages"]):
            if idx >= n_slides: sys.exit(f"{sc}: page index {idx} >= {n_slides} slides (stale pages/{sc}.json?)")
            out.append((sc, idx, meta["first_page"] + k))
        expected = meta["first_page"] + len(meta["pages"])
    return out


def make_pdf(deck: str):
    sys.path.insert(0, str(ROOT))
    from ieslides.cli import _last_frame
    build = ROOT / "build" / deck
    if not (build / "scenes.json").exists(): sys.exit(f"build {deck} first")
    ims = []
    for sc, idx, n in pages(build):
        s = json.loads((build / "slides" / f"{sc}.json").read_text())["slides"][idx]
        ims.append(_last_frame(build / s["file"]).convert("RGB"))
    (ROOT / "pdf").mkdir(exist_ok=True)
    out = ROOT / "pdf" / f"{deck}.pdf"
    ims[0].save(out, save_all=True, append_images=ims[1:], resolution=144, quality=92)
    st = build / "stills"; st.mkdir(exist_ok=True)
    for f in st.glob("*.png"): f.unlink()
    for k, im in enumerate(ims, 1): im.resize((640, 360)).save(st / f"page_{k:02d}.png")
    print(f"PDF -> {out}  ({len(ims)} pages, {out.stat().st_size / 1e6:.1f} MB); page stills in {st}")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("deck")
    p.add_argument("-q", "--quality", choices=["draft", "final", "high"], default="final")
    p.add_argument("--no-animations", action="store_true")
    p.add_argument("--clean", action="store_true")
    p.add_argument("-j", "--jobs", type=int)
    p.add_argument("--section", action="append")
    p.add_argument("--pdf-only", action="store_true")
    a = p.parse_args()
    if not a.pdf_only:
        r = render(a)
        if r: sys.exit(r)
        b = ROOT / "build" / a.deck
        shutil.copyfile(b / "index.html", b / f"{a.deck}.html")
        print(f"HTML -> {b / (a.deck + '.html')}")
    make_pdf(a.deck)


if __name__ == "__main__":
    main()
