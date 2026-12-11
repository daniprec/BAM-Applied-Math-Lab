"""Template gallery: renders every layout of the active template (and every element on its own) to PNG.

    ieslides layouts scitech          ->  build/template_scitech/{contact_sheet,layout_*,element_*,palette}.png
Use it to see what a template offers before building slides, and to check a deck's template overrides."""
import os, sys
from pathlib import Path
from manim import Scene, config, tempconfig, Text, Rectangle, VGroup, ImageMobject
from PIL import Image, ImageDraw
from ieslides.theme import TEMPLATE, asset, X, Y, SW, SH, WHITE, T, W_BOLD

OUT = Path(os.environ.get("IESLIDES_GALLERY_OUT", "build/template_gallery")); OUT.mkdir(parents=True, exist_ok=True)

def _element(eid):
    e = TEMPLATE.elements[eid]; fx, fy, fw, fh = e["rect"]
    if "color" in e: m = Rectangle(width=SW(fw), height=SH(fh), fill_color=e["color"], fill_opacity=1, stroke_width=0)
    else:
        m = ImageMobject(asset(e["file"])); m.stretch_to_fit_width(SW(fw)); m.stretch_to_fit_height(SH(fh))
    m.move_to([X(fx + fw / 2), Y(fy + fh / 2), 0]); m.set_z_index(TEMPLATE.order[eid]); return m

def _shot(ids, name, caption):
    class G(Scene):
        def construct(self):
            for i in ids: self.add(_element(i))
            cap = T(caption, 9, WHITE, W_BOLD).to_corner([-1, 1, 0]).shift([0.2, -0.15, 0]); cap.set_z_index(999)
            if os.environ.get("IESLIDES_GALLERY_CAPTION", "0") == "1": self.add(cap)
            self.wait(0.05)
    with tempconfig({"quality": "low_quality", "write_to_movie": False, "disable_caching": True, "verbosity": "ERROR", "progress_bar": "none", "media_dir": str(OUT / "_m")}):
        s = G(); s.render(); im = s.renderer.camera.get_image().convert("RGB")
    im.save(OUT / f"{name}.png"); return im

def main():
    shots = []
    dark = next((k for k, v in TEMPLATE.elements.items() if k.startswith("bg_")), None)
    for ln in TEMPLATE.layouts:
        shots.append((f"layout: {ln}", _shot(TEMPLATE.layout_ids(ln), f"layout_{ln}", ln)))
    for eid, e in TEMPLATE.elements.items():
        base = [] if eid.startswith("bg_") else ([dark] if dark else [])
        shots.append((f"element: {eid}", _shot(base + [eid], f"element_{eid}", eid)))
    cols = 4; w, h = shots[0][1].size; w2, h2 = w // 2, h // 2
    sheet = Image.new("RGB", (w2 * cols, (h2 + 22) * ((len(shots) + cols - 1) // cols)), (20, 20, 20)); d = ImageDraw.Draw(sheet)
    for k, (cap, im) in enumerate(shots):
        x, y = (k % cols) * w2, (k // cols) * (h2 + 22)
        sheet.paste(im.resize((w2, h2)), (x, y + 22)); d.text((x + 6, y + 5), cap, fill=(230, 230, 230))
    sheet.save(OUT / "contact_sheet.png")
    pal = Image.new("RGB", (120 * len(TEMPLATE.palette), 90), (20, 20, 20)); dp = ImageDraw.Draw(pal)
    for i, (k, v) in enumerate(TEMPLATE.palette.items()):
        dp.rectangle([i * 120 + 4, 4, i * 120 + 116, 60], fill=v); dp.text((i * 120 + 6, 66), f"{k} {v}", fill=(230, 230, 230))
    pal.save(OUT / "palette.png")

if __name__ == "__main__": main()
