"""Deck loading + validation (no rendering)."""
from __future__ import annotations
from pathlib import Path
import yaml
from .slides import make_section

SLIDE_TYPES = {"title", "bullets", "quote", "image", "bar_chart", "formula", "flow", "custom"}

def load_deck(deck_dir):
    deck_dir = Path(deck_dir).resolve()
    cfg = yaml.safe_load((deck_dir / "deck.yaml").read_text(encoding="utf-8"))
    cfg["_dir"] = deck_dir
    return cfg

def validate(cfg) -> list[str]:
    errs, d = [], cfg["_dir"]
    seen = set()
    for sec in cfg.get("sections", []):
        sid = sec.get("id")
        if not sid or sid in seen: errs.append(f"section id missing or duplicate: {sid!r}")
        seen.add(sid)
        kind = sec.get("kind", "slides")
        if kind == "python":
            if not (d / sec["file"]).exists(): errs.append(f"[{sid}] file not found: {sec['file']}")
            if not sec.get("scenes"): errs.append(f"[{sid}] python section needs `scenes:`")
        elif kind == "slides":
            for i, s in enumerate(sec.get("slides", []), 1):
                if s.get("type") not in SLIDE_TYPES: errs.append(f"[{sid}#{i}] unknown type {s.get('type')!r}")
                if s.get("type") == "bar_chart" and not (d / s.get("csv", "")).exists(): errs.append(f"[{sid}#{i}] csv not found: {s.get('csv')}")
                if s.get("type") == "custom" and ":" not in s.get("call", ""): errs.append(f"[{sid}#{i}] custom needs call: module:function")
                if s.get("transition") not in (None, "cut", "fade", "slide"): errs.append(f"[{sid}#{i}] transition must be cut|fade|slide")
        else: errs.append(f"[{sid}] unknown kind {kind!r}")
    return errs

def section_class(deck_dir, section_id, module):
    cfg = load_deck(deck_dir)
    sec = next(s for s in cfg["sections"] if s["id"] == section_id)
    name = "S_" + "".join(c if c.isalnum() else "_" for c in section_id)
    return make_section(sec, cfg["_dir"], cfg.get("defaults"), name=name, module=module)
