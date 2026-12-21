"""Everything a deck scene needs:  from ieslides.api import *"""
from .theme import *          # noqa: F401,F403  palette, geometry, para/title/shapes, pic helpers, Wipe
from .components import *     # noqa: F401,F403  Pipeline, chip, grid, fit, swap_title ...
from .slides import IESlide, YamlSection, make_section   # noqa: F401
