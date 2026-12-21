# Lecture slides (manim + manim-slides)

Lecture decks for Mathematical Modeling, written as code in the official IE University SciTech format
(white background, Montserrat, IE School of Science & Technology logos).

Each deck builds two outputs:

| output | where | in git? |
|---|---|---|
| Animated HTML, one self-contained offline file | `build/<deck>/<deck>.html` | no, local only |
| PDF for students, one page per slide | `pdf/<deck>.pdf` | yes, linked from the website |
| Narrated video (optional) | `video/<deck>.mp4` | no, local only |

The PDF holds the **final state of each page** only. Inside a page, the HTML can reveal things click by click
(a highlighted term, a curve being drawn); those intermediate states never reach the PDF.

## Layout

```
ieslides/      slide framework: template system, text engine, layout checks, HTML player
  templates/scitech_course/template.yaml   colours, fonts, logos and the four layouts (cover, divider, content, content_wide)
course/        course layer: the Lecture base class (pages, clicks, narration) and maths helpers (equation highlights, axes)
assets/        logos, the two cover/divider photos and the light panels
decks/<deck>/  deck.yaml + custom/*.py scenes (one scene per section, rendered in parallel)
build.py       render -> HTML + page-only PDF
video.py       narrated MP4 from the build (Andrew voice, edge-tts)
```

## Build

Needs Python 3.11 to 3.13, `manim==0.19.0`, `manim-slides==5.7.0`, `pyyaml`, `pillow<13`, LaTeX (MiKTeX or TeX Live)
and the Montserrat font. From this folder:

```bash
python build.py session01 -q draft --no-animations   # fast layout check
python build.py session01                            # final 1080p render: HTML + PDF
python build.py session01 --section model            # re-render one section only
```

Open `build/session01/session01.html` in a browser. Arrow keys advance, `A` toggles animations, `S` opens the speaker
view with the narration as notes, `F` is fullscreen.

## Writing a deck

```python
from course.lecture import *

class Intro(Lecture):
    first_page = 1                      # page number of the first page of this scene
    def build(self):
        eq = tex(r"\frac{dN}{dt}", "=", "r", "N", r"\left(1-\frac{N}{K}\right)")
        self.new_page("The logistic **model**", eq, say="Narration for this click.")
        self.step(say="Narration for the next click.")
        self.highlight(eq, 3, 0, "population")      # tint + brace + label on piece 3
```

* `new_page(title, *content, say=...)` starts a page; `step(say=...)` adds a click within the page.
* `say=` is the narration of that click: it becomes the HTML speaker notes and the voice-over script.
* Keep text short, at least 12 pt, and put the full argument in the website notes instead.

## Narrated video

```bash
python video.py session01            # voices every click with en-US-AndrewNeural, then assembles video/session01.mp4
```
The narration text is sent to Microsoft's online speech service through `edge-tts`; nothing else is sent.
