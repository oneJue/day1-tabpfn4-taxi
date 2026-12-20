"""Overhead city and light trails for the data sequences. Street layout is illustrative."""

import itertools
from functools import cache
from math import hypot, sin
from random import Random

import numpy as np
from PIL import Image, ImageDraw, ImageFilter
from visuals import GOLD, ICE, INK, MIST, SCALE, SIZE, WHITE, Page, clamp, enter, mix


def _street(x, y):
    return x + y * 0.28 - 201, y - x * 0.12 + 140


@cache
def _blocks():
    w, h = 2600, 1650
    im = Image.new("RGB", (w, h), "#080F20")
    r = Random(2413)
    d = ImageDraw.Draw(im)
    for x in range(-300, w + 470, 158):
        for y in range(-140, h + 180, 82):

            def corner(dx, dy, x=x, y=y):
                return _street(x + dx, y + dy)

            def lot(l, t, right, bottom, c):
                d.polygon(
                    [corner(l, t), corner(right, t), corner(right, bottom), corner(l, bottom)], c
                )

            lot(0, 0, 157, 81, "#42405A" if x % 3 == 0 else "#2F3749")
            lot(8, 6, 151, 77, "#0E1B31")
            start = 11
            while start < 139:
                end = min(147, start + r.randint(19, 57))
                lot(start, 11, end, 72, r.choice(["#243854", "#202640", "#18253A", "#1B3143"]))
                if end - start > 16:
                    lot(start + 3, 15, end - 5, 66, "#15233B")
                    lot(start + 6, 28, end - 7, 48, "#1E2D47")
                    for dy in range(18, 65, 7):
                        if r.random() < 0.6:
                            lot(
                                start,
                                dy,
                                start + 2,
                                dy + 3,
                                r.choice(["#93765C", "#C68E5C", "#586883"]),
                            )
                start = end + 4
            for dx in range(3, 156, 25):
                if r.random() < 0.5:
                    lot(dx, 2, dx + 5, 4, "#B88A5E")
    return im.filter(ImageFilter.GaussianBlur(0.81))


@cache
def _falloff():
    y, x = np.ogrid[-1 : 1 : complex(SIZE[1]), -1 : 1 : complex(SIZE[0])]
    return Image.fromarray(np.uint8(45 + 170 * np.clip(0.45 * (x - 0.61) ** 2 + 0.89 * y**2, 0, 1)))


def overhead(t, zoom=1, brightness=0.42, *, trip=None):
    """Keep the route, the traffic and the blocks in the same camera space."""
    blocks = _blocks()
    w, h = SIZE
    cx = 1253 + 45 * sin(0.45 * t + 1.2)
    cy = 883 + 14 * sin(0.38 * t)
    left, top = cx - 0.5 * w / zoom, cy - 0.5 * h / zoom

    def project(x, y):
        px, py = _street(x, y)
        return (px - left) * zoom / SCALE, (py - top) * zoom / SCALE

    im = blocks.resize(
        SIZE, Image.Resampling.BILINEAR, box=(left, top, left + w / zoom, top + h / zoom)
    )
    g = Page(im)
    for i in range(176):
        speed = 33 + i % 11 * 4
        pos = speed * t * (-1 if i % 3 else 1) + 371 * i
        if i % 4:
            x, y = pos % 3000 - 200, 82 * (i * 7 % 20) - 140 + 3
            direction = (10, -1.2)
        else:
            x, y = (i // 4 * 13 % 18) * 158 - 297, pos % 2110 - 140
            direction = (2.8, 10)
        xx, yy = project(x, y)
        if -20 < xx < 1300 and -20 < yy < 740:
            dx, dy = direction
            color = GOLD if i % 3 else ICE
            g.line([(xx, yy), (xx + dx * zoom, yy + dy * zoom)], color, 1.6 * zoom, 0.82)
    shade = _falloff().point(lambda p: round(255 - (255 - p) * brightness))
    im.paste(INK, (0, 0, w, h), shade)
    if trip is not None:
        _connection(g, project, *trip)
    return g


def route(g, points, progress, color=GOLD, width=5, alpha=1):
    """Draw a stroke at constant path speed; return its leading edge."""
    segments = list(itertools.pairwise(points))
    lengths = [hypot(b[0] - a[0], b[1] - a[1]) for a, b in segments]
    remaining = clamp(progress) * sum(lengths)
    shown = [points[0]]
    for (a, b), length in zip(segments, lengths):
        p = clamp(remaining / max(0.001, length))
        shown.append((mix(a[0], b[0], p), mix(a[1], b[1], p)))
        remaining -= length
        if remaining <= 0:
            break
    for scale, opacity in [(4, 0.05), (2, 0.13), (1, 1)]:
        g.line(shown, color, width * scale, alpha * opacity)
    return shown[-1]


def beacon(g, x, y, color=GOLD, alpha=1):
    for radius, opacity in ((23, 0.11), (15, 0.28), (9, 1)):
        g.dot(x, y, radius, color, opacity * alpha)
    g.dot(x, y, 4, INK, alpha)


def _connection(g, project, ride, t, alpha):
    corners = [(7, 13), (8, 13), (8, 12), (10, 12), (10, 13), (11, 13), (11, 12), (12, 12)]
    pts = [project(158 * i - 296, 82 * j - 137) for i, j in corners]
    g.line(pts, INK, 13, alpha)
    head = route(g, pts, enter(t, 0.15, 4.5), width=6, alpha=alpha)
    beacon(g, *head, WHITE, alpha)
    for i, (pos, zone, caption) in enumerate(
        [(pts[0], ride.pickup_zone, "Pickup"), (pts[-1], ride.destination_zone, "Destination")]
    ):
        x, y = pos
        a = alpha * enter(t, i * 2.9, 0.44)
        beacon(g, x, y, GOLD, a)
        g.text(x, y + 35, caption, 25, "sans", MIST, "m", a)
        g.text(x, y + 77, f"Zone {zone}", 32, "bold", WHITE, "m", a)
