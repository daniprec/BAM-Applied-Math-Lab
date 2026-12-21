"""ieslides CLI:  build | pdf | stills | check | list | layouts   (course decks: use ../build.py)"""
from __future__ import annotations
import argparse, json, os, shutil, subprocess, sys
from pathlib import Path
from .deck import load_deck, validate

ROOT = Path.cwd()

def _env(deck_dir: Path, build: Path, animate: bool):
    e = dict(os.environ)
    tpl = (load_deck(deck_dir).get("template") or {})
    if isinstance(tpl, str): tpl = {"use": tpl}
    e["IESLIDES_TEMPLATE"] = str(tpl.get("use", "scitech_course"))
    ov = {k: tpl[k] for k in ("palette", "elements", "layouts", "typography", "defaults") if k in tpl}
    e["IESLIDES_TEMPLATE_OVERRIDES"] = json.dumps(ov)
    e["IESLIDES_ASSET_DIRS"] = os.pathsep.join(str(d) for d in [deck_dir / "assets", deck_dir.parent.parent / "assets"] if d.exists())   # optional per-deck overrides first, then the shared <repo>/assets
    e["IESLIDES_ANIMATE"] = "1" if animate else "0"
    e["IESLIDES_REPORT"] = str(build / "layout_report.txt")
    e["PYTHONPATH"] = os.pathsep.join([str(deck_dir), str(deck_dir / "custom"), e.get("PYTHONPATH", "")])
    return e

def _resolve(arg):
    p = Path(arg)
    if (p / "deck.yaml").exists(): return p.resolve()
    if (ROOT / "decks" / arg / "deck.yaml").exists(): return (ROOT / "decks" / arg).resolve()
    sys.exit(f"deck not found: {arg} (looked for {p}/deck.yaml and decks/{arg}/deck.yaml)")

def cmd_check(a):
    cfg = load_deck(_resolve(a.deck)); errs = validate(cfg)
    for e in errs: print("ERROR", e)
    print("OK" if not errs else f"{len(errs)} problem(s)"); return 1 if errs else 0

def cmd_list(a):
    for d in sorted((ROOT / "decks").glob("*/deck.yaml")):
        cfg = load_deck(d.parent); print(f"{d.parent.name:28s} {cfg.get('deck', {}).get('title', '')}")
        for s in cfg["sections"]: print(f"    - {s['id']:20s} {s.get('kind', 'slides')}")
    return 0

def cmd_layouts(a):
    """Render every layout of a template (and every element on its own) to PNG + contact sheet: the template gallery."""
    out = Path(a.out or ROOT / "build" / f"template_{a.template}"); out.mkdir(parents=True, exist_ok=True)
    scene = Path(__file__).parent / "gallery.py"
    e = dict(os.environ); e.update(IESLIDES_TEMPLATE=a.template, IESLIDES_ANIMATE="0", IESLIDES_GALLERY_OUT=str(out))
    e["PYTHONPATH"] = os.pathsep.join([str(Path(__file__).parent.parent), e.get("PYTHONPATH", "")])
    r = subprocess.run([sys.executable, str(scene)], env=e)
    print(f"gallery -> {out}/ (contact_sheet.png, layout_*.png, element_*.png)"); return r.returncode

def cmd_new(a):
    src = Path(__file__).parent / "templates" / "deck_template"; dst = ROOT / "decks" / a.name
    if dst.exists(): sys.exit(f"{dst} already exists")
    shutil.copytree(src, dst); print(f"created {dst}  ->  edit deck.yaml, then: ieslides build {a.name}"); return 0

def _render_all(jobs, build: Path, env, q, workers) -> bool:
    """Render each section in its own manim process, up to `workers` at once (default: one per CPU core).
    Sections never share a file: each gets its own media dir (build/media/<id>: partial movies, Tex/text caches) and its
    own layout report (build/reports/<id>.txt); manim-slides writes slides/<Scene>.json + slides/files/<Scene>/, one per
    scene. Reports are joined in deck order, so layout_report.txt and the slide order match a sequential build.
    workers == 1: today's sequential build, manim output on the terminal, stops at the first failure.
    workers > 1: manim output goes to build/logs/<id>.log; every section runs, failures are listed with their log tail.
    The slowest sections of the previous build (build/render_times.json) are started first, so they do not end up last."""
    import concurrent.futures as cf, time
    workers = max(1, min(workers or os.cpu_count() or 1, len(jobs) or 1))
    logs, reps = build / "logs", build / "reports"; logs.mkdir(exist_ok=True); reps.mkdir(exist_ok=True)
    for j in jobs: (reps / f"{j[0]}.txt").unlink(missing_ok=True)
    def run(job):
        sid, file, names = job; rep = reps / f"{sid}.txt"; rep.write_text("", encoding="utf-8")
        e = dict(env, IESLIDES_REPORT=str(rep))
        cmd = [sys.executable, "-m", "manim", f"-q{q}", "--media_dir", str(build / "media" / sid), "--disable_caching"]
        print(f"== rendering {sid}: {', '.join(names)}", flush=True); t = time.time()
        if workers == 1: return subprocess.run([*cmd, str(file), *names], cwd=build, env=e).returncode, time.time() - t
        e["PYTHONIOENCODING"] = "utf-8"
        with open(logs / f"{sid}.log", "w", encoding="utf-8") as log:
            r = subprocess.run([*cmd, "--progress_bar", "none", str(file), *names], cwd=build, env=e, stdout=log, stderr=subprocess.STDOUT)
        return r.returncode, time.time() - t
    failed = []
    if workers == 1:
        for job in jobs:
            if run(job)[0]: failed.append(job[0]); break
    else:
        print(f"== {len(jobs)} sections, {workers} in parallel (manim logs: {logs})", flush=True)
        tf = build / "render_times.json"; times = json.loads(tf.read_text()) if tf.exists() else {}
        with cf.ThreadPoolExecutor(workers) as ex:
            futs = {ex.submit(run, j): j[0] for j in sorted(jobs, key=lambda j: -times.get(j[0], 1e9))}
            for n, f in enumerate(cf.as_completed(futs), 1):
                rc, dt = f.result(); sid = futs[f]
                print(f"   {'FAILED' if rc else 'done'} {sid}  ({dt:.0f} s)  [{n}/{len(jobs)}]", flush=True)
                if rc: failed.append(sid)
                else: times[sid] = round(dt, 1)
        tf.write_text(json.dumps(times, indent=1))
        failed = [j[0] for j in jobs if j[0] in failed]          # deck order
        for sid in failed:
            tail = (logs / f"{sid}.log").read_text(encoding="utf-8", errors="replace").splitlines()[-40:]
            print(f"\n---- {sid}: last lines of {logs / (sid + '.log')}\n" + "\n".join(tail))
    (build / "layout_report.txt").write_text("".join((reps / f"{j[0]}.txt").read_text(encoding="utf-8") for j in jobs if (reps / f"{j[0]}.txt").exists()), encoding="utf-8")
    if failed: print(f"render failed in section{'s' if len(failed) > 1 else ''} {', '.join(failed)}")
    return not failed

def cmd_build(a):
    deck = _resolve(a.deck); cfg = load_deck(deck); errs = validate(cfg)
    if errs: print("\n".join("ERROR " + e for e in errs)); return 1
    out = ROOT / "build" / deck.name; build = out
    if a.clean and out.exists(): shutil.rmtree(out)
    build.mkdir(parents=True, exist_ok=True); (build / "layout_report.txt").write_text("")
    env = _env(deck, build, not a.no_animations)
    q = {"draft": "l", "final": "m", "high": "h"}[a.quality]
    scenes, jobs = [], []          # jobs: (section id, scene file, scene names), rendered by _render_all
    only = set(a.section or [])
    def _names(sec): return sec["scenes"] if sec.get("kind", "slides") == "python" else ["S_" + "".join(c if c.isalnum() else "_" for c in sec["id"])]
    for sec in cfg["sections"]:
        if only and sec["id"] not in only:
            # partial rebuild: keep previously rendered scenes in the final HTML
            scenes += [n for n in _names(sec) if (build / "slides" / f"{n}.json").exists()]
            continue
        if sec.get("kind", "slides") == "python":
            file = deck / sec["file"]; names = sec["scenes"]
        else:
            file = build / f"_sec_{sec['id']}.py"
            cls = "S_" + "".join(c if c.isalnum() else "_" for c in sec["id"])
            file.write_text(f"from ieslides.deck import section_class\n{cls} = section_class(r'{deck}', '{sec['id']}', __name__)\n")
            names = [cls]
        jobs.append((sec["id"], file, names)); scenes += names
    if not _render_all(jobs, build, env, q, a.jobs): return 1
    # convert -> one HTML with the animations on/off switch
    import manim_slides
    tpl = Path(manim_slides.__file__).parent / "templates" / "revealjs.html"
    from .player import patched_template
    (build / "_template.html").write_text(patched_template(str(tpl)), encoding="utf-8")
    html = build / "index.html"
    print("== converting to HTML", flush=True)
    r = subprocess.run([sys.executable, "-m", "manim_slides", "convert", "--one-file", "--offline", "--use-template", str(build / "_template.html"), *scenes, str(html)], cwd=build, env=env)
    if r.returncode: return r.returncode
    (build / "scenes.json").write_text(json.dumps(scenes))
    rep = (build / "layout_report.txt").read_text(encoding="utf-8").strip()
    print(f"\nDONE -> {html}  ({html.stat().st_size/1e6:.1f} MB)")
    if rep: print("\nLAYOUT WARNINGS (text spilling its box / off-frame):\n" + rep)
    else: print("layout check: no problems found")
    return 1 if (rep and a.strict) else 0

def _last_frame(video: Path):
    """Final frame of one slide clip as a PIL image (PyAV; no ffmpeg binary needed)."""
    import av
    with av.open(str(video)) as c:
        st = c.streams.video[0]
        if st.duration and st.time_base:
            c.seek(max(0, int(st.duration - 1.0 / st.time_base)), stream=st, any_frame=False)
        last = None
        for fr in c.decode(st): last = fr
        if last is None:            # seek overshot: decode from the start
            c.seek(0)
            for fr in c.decode(st): last = fr
        return last.to_image()


def _slide_images(build: Path):
    scenes = json.loads((build / "scenes.json").read_text())
    for sc in scenes:
        cfg = json.loads((build / "slides" / f"{sc}.json").read_text())
        for s in cfg["slides"]:
            yield sc, _last_frame(build / s["file"])


def cmd_stills(a):
    deck = _resolve(a.deck); build = ROOT / "build" / deck.name; st = build / "stills"; st.mkdir(exist_ok=True)
    for f in st.glob("*.png"): f.unlink()
    ims = []
    for n, (sc, im) in enumerate(_slide_images(build), 1):
        im = im.resize((640, round(640 * im.height / im.width))); im.save(st / f"{n:03d}_{sc}.png"); ims.append(im)
    from PIL import Image
    if ims:
        w, h = ims[0].size; cols = 4; sheet = Image.new("RGB", (w * cols, h * ((len(ims) + cols - 1) // cols)))
        for k, im in enumerate(ims): sheet.paste(im, ((k % cols) * w, (k // cols) * h))
        sheet.save(st / "contact_sheet.png"); print(f"{len(ims)} stills -> {st}/ (contact_sheet.png)")
    return 0


def cmd_pdf(a):
    """One PDF page per slide (its final frame), next to the HTML: build/<deck>/<deck>.pdf"""
    deck = _resolve(a.deck); build = ROOT / "build" / deck.name
    if not (build / "scenes.json").exists(): sys.exit(f"build {deck.name} first")
    pages = [im.convert("RGB") for _, im in _slide_images(build)]
    out = build / f"{deck.name}.pdf"
    pages[0].save(out, save_all=True, append_images=pages[1:], resolution=144)
    print(f"PDF -> {out}  ({len(pages)} pages, {out.stat().st_size/1e6:.1f} MB)")
    return 0



JOBS_HELP = "sections rendered in parallel (default: one per CPU core; 1 = one after another, output on the terminal)"

def main():
    p = argparse.ArgumentParser(prog="ieslides"); sp = p.add_subparsers(dest="cmd", required=True)
    b = sp.add_parser("build", help="render a deck to build/<deck>/index.html"); b.add_argument("deck")
    b.add_argument("-q", "--quality", choices=["draft", "final", "high"], default="final")
    b.add_argument("--no-animations", action="store_true", help="bake instant cuts (also quicker to render)")
    b.add_argument("--section", action="append", help="render only this section id (repeatable)")
    b.add_argument("--clean", action="store_true"); b.add_argument("--strict", action="store_true", help="exit 1 on layout warnings")
    b.add_argument("-j", "--jobs", type=int, default=0, metavar="N", help=JOBS_HELP)
    b.set_defaults(fn=cmd_build)
    pd_ = sp.add_parser("pdf", help="PDF of a built deck, one page per slide"); pd_.add_argument("deck"); pd_.set_defaults(fn=cmd_pdf)
    s = sp.add_parser("stills", help="one PNG per slide + contact sheet (after build)"); s.add_argument("deck"); s.set_defaults(fn=cmd_stills)
    c = sp.add_parser("check", help="validate deck.yaml without rendering"); c.add_argument("deck"); c.set_defaults(fn=cmd_check)
    l = sp.add_parser("list", help="list decks"); l.set_defaults(fn=cmd_list)
    g = sp.add_parser("layouts", help="template gallery: render every layout/element of a template"); g.add_argument("template", nargs="?", default="scitech_course"); g.add_argument("-o", "--out"); g.set_defaults(fn=cmd_layouts)
    n = sp.add_parser("new", help="scaffold a new deck"); n.add_argument("name"); n.set_defaults(fn=cmd_new)
    a = p.parse_args(); sys.exit(a.fn(a))
