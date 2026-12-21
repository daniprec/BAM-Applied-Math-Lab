"""Template loader: palette, typography, ELEMENTS (logos, backgrounds, bubbles, photos) and LAYOUTS.

A template is a folder  templates/<name>/template.yaml  (or any path).  Elements are placed as fractions
of the frame; a layout is an ordered list of element ids.  Decks can override anything:

    # deck.yaml
    template:
      use: scitech
      palette:  {green: "#00A651"}
      elements: {logo_brand: {file: my_logo.png}}          # swap one logo everywhere
      layouts:  {my_cover: [bg_dark, glow_right, logo_ie]}   # add / redefine a layout
"""
from __future__ import annotations
import copy
from pathlib import Path
import yaml

TEMPLATES_DIR = Path(__file__).parent / "templates"

def _merge(a: dict, b: dict) -> dict:
    out = copy.deepcopy(a)
    for k, v in (b or {}).items():
        out[k] = _merge(out[k], v) if isinstance(v, dict) and isinstance(out.get(k), dict) else v
    return out

class Template:
    def __init__(self, data: dict):
        self.data = data
        self.name = data.get("name", "template")
        self.palette = data.get("palette", {})
        self.elements: dict = data.get("elements", {})
        self.layouts: dict = data.get("layouts", {})
        self.defaults: dict = data.get("defaults", {})
        self.order = {k: i for i, k in enumerate(self.elements)}       # z-order = order of definition

    @classmethod
    def load(cls, name_or_path="scitech", overrides=None) -> "Template":
        p = Path(name_or_path)
        f = p if p.suffix in (".yaml", ".yml") else (p / "template.yaml" if p.is_dir() else TEMPLATES_DIR / str(name_or_path) / "template.yaml")
        data = yaml.safe_load(f.read_text(encoding="utf-8"))
        if overrides: data = _merge(data, overrides)
        return cls(data)

    # -- queries ----------------------------------------------------------------------------------
    def layout_ids(self, name: str) -> list[str]:
        if name not in self.layouts: raise KeyError(f"layout '{name}' not in template '{self.name}' (have: {', '.join(self.layouts)})")
        ids = list(self.layouts[name])
        for i in ids:
            if i not in self.elements: raise KeyError(f"layout '{name}' uses unknown element '{i}'")
        return sorted(ids, key=lambda i: self.order[i])

    def tone(self, name: str) -> str:
        """'light' if the layout has a light background element (text should be dark), else 'dark'."""
        return "light" if any(self.elements[i].get("tone") == "light" for i in self.layouts[name]) else "dark"

    def validate(self) -> list[str]:
        from .theme import asset
        errs = []
        for k, e in self.elements.items():
            if "file" in e:
                try: asset(e["file"])
                except FileNotFoundError: errs.append(f"element '{k}': file '{e['file']}' not found")
            elif "color" not in e: errs.append(f"element '{k}': needs file or color")
            if len(e.get("rect", [])) != 4: errs.append(f"element '{k}': rect must be [fx, fy, fw, fh]")
        for ln in self.layouts:
            try: self.layout_ids(ln)
            except KeyError as ex: errs.append(str(ex))
        return errs
