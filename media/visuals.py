"""A 1280 × 720 coordinate system on a full HD canvas."""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path

import matplotlib
from PIL import ImageDraw, ImageFont

W, H, SCALE = 1280, 720, 1.5
SIZE = (1920, 1080)
INK = "#091326"
GOLD = "#FFC749"
ICE = "#82E1DB"
WHITE = "#FFF7E7"
MIST = "#BCCCE3"
CORAL = "#FF9981"
GRID = "#415573"

FONTS = Path(matplotlib.get_data_path()) / "fonts/ttf"
FACES = {
    "roman": "STIXGeneral.ttf",
    "italic": "STIXGeneralItalic.ttf",
    "sans": "DejaVuSans.ttf",
    "bold": "DejaVuSans-Bold.ttf",
    "mono": "DejaVuSansMono.ttf",
}


def clamp(value):
    return max(0.0, min(1.0, float(value)))


def ease(value):
    value = clamp(value)
    return value * value * (3 - 2 * value)


def enter(time, start=0, duration=0.52):
    return ease((time - start) / duration)


def mix(a, b, t):
    return a + (b - a) * t


@lru_cache(maxsize=128)
def rgb(value):
    return tuple(bytes.fromhex(value.lstrip("#")))


def points(values):
    return [(round(SCALE * x), round(SCALE * y)) for x, y in values]


@lru_cache(maxsize=128)
def font(face, size):
    return ImageFont.truetype(str(FONTS / FACES[face]), round(size * SCALE))


class Page:
    def __init__(self, im):
        self.im = im
        self.d = ImageDraw.Draw(im, "RGBA")

    def line(self, coords, color, width=1, alpha=1):
        self.d.line(
            points(coords),
            (*rgb(color), round(clamp(alpha) * 255)),
            width=max(1, round(width * SCALE)),
            joint="curve",
        )

    def dot(self, x, y, r, color, alpha=1):
        self.d.ellipse(
            points([(x - r, y - r), (x + r, y + r)]), (*rgb(color), round(clamp(alpha) * 255))
        )

    def text(self, x, y, value, size, face="sans", color=WHITE, align="l", alpha=1):
        if alpha <= 0:
            return
        self.d.text(
            points([(x, y)])[0],
            str(value),
            font=font(face, size),
            fill=(*rgb(color), round(clamp(alpha) * 255)),
            anchor=align + "t",
        )

    def label(self, x, y, value, alpha=1, color=GOLD):
        self.text(x, y, value, 20, "mono", color, alpha=alpha)
