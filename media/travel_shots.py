"""The passenger's question and reply play over two uninterrupted tracking shots."""

from functools import cache

import numpy as np
from city_lens import avenue
from PIL import Image
from visuals import GOLD, ICE, INK, MIST, SIZE, WHITE, Page, enter, mix


@cache
def _shade():
    # A feathered exposure adjustment leaves the moving skyline visible.
    y, x = np.ogrid[0 : 1 : complex(SIZE[1]), 0 : 1 : complex(SIZE[0])]
    strength = 1 / (1 + np.exp((x - 0.52) * 18)) * 1 / (1 + np.exp((y - 0.73) * 14))
    return Image.fromarray(np.uint8(241 * strength))


def _ride(t, exposure, late=False):
    im = avenue(t, late)
    if exposure > 0:
        mask = _shade() if exposure == 1 else _shade().point(lambda val: round(val * exposure))
        im.paste(INK, (0, 0, *SIZE), mask)
    return Page(im)


def departure(v, t, q, duration):
    ride = v.ride_example
    g = _ride(t, 0.18 + 0.82 * enter(t, q[1] - 0.55, 0.7))
    # No opening slate. Let the first frame establish the place on its own.
    a = enter(t, 0.48) * (1 - enter(t, q[1] - 0.65))
    g.text(94, 74, "N E W   Y O R K   C I T Y", 21, "bold", WHITE, alpha=a)
    g.text(94, 113, "January 2024", 23, "sans", WHITE, alpha=a)
    a = enter(t, q[1] - 0.22, 0.36) * (1 - enter(t, q[3] - 0.36, 0.36))
    if a:
        y = 122 + (1 - a) * 17
        g.dot(98, y + 7, 6, ICE, a)
        g.label(118, y, "MAYA   /   NOW", a, MIST)
        g.text(88, y + 53, "How long until", 78, "roman", alpha=a)
        g.text(88, y + 135, "you get here?", 82, "italic", GOLD, alpha=a)
    a = enter(t, q[3] - 0.12) * (1 - enter(t, q[4] - 0.42, 0.42))
    if a:
        g.label(93, 95, "TabPFN-4    /    NYC TAXI", a)
        g.text(88, 149 + 12 * (1 - a), "How much", 86, "roman", alpha=a)
        g.text(88, 237 + 12 * (1 - a), "history helps?", 86, "italic", GOLD, alpha=a)
    a = enter(t, q[4] - 0.12)
    if a:
        g.label(
            92,
            94,
            f"ZONE {ride.pickup_zone}  →  ZONE {ride.destination_zone}     /     TRIP ESTIMATES",
            a,
            MIST,
        )
        for j, (title, value, c) in enumerate(
            [("Random 100k", ride.sample_min, WHITE), ("Full history", ride.estimated_min, GOLD)]
        ):
            f = enter(t, q[4 + j] - 0.05, 0.58)
            y = 166 + 107 * j + 15 * (1 - f)
            g.text(92, y + 16, title, 28, "sans", MIST, alpha=f)
            g.text(596, y, f"{value:.1f} min", 52, "bold", c, "r", f)
        g.text(92, 384, "Which was closer?", 44, "italic", alpha=enter(t, q[6] - 0.14))
    return g.im


def arrival(v, t, q, duration):
    ride = v.ride_example
    g = _ride(t, 1, late=True)
    a = (1 - enter(t, q[2] - 0.42, 0.42)) * enter(t, 0)
    if a:
        g.label(
            92, 103, f"BACK IN THE CAB    /    {ride.pickup_zone}  →  {ride.destination_zone}", a
        )
        g.text(88, 166, f"Only {ride.route_history}", 74, "roman", alpha=a)
        g.text(88, 243, "earlier trips.", 75, "italic", GOLD, alpha=a)
        b = enter(t, q[1]) * a
        g.text(92, 403, f"Full history: {ride.estimated_min:.1f} min", 34, "bold", alpha=b)
    a = enter(t, q[2] - 0.24, 0.32) * (1 - enter(t, q[4] - 0.5, 0.44))
    if a:
        g.label(92, 86, "REPLY TO MAYA", a, ICE)
        g.text(86, 139, "“About twenty minutes.”", 54, "italic", alpha=a)
        b = enter(t, q[3] - 0.08) * a
        g.text(92, 237, f"Actual ride   {ride.actual_min:.2f} min", 35, "bold", GOLD, alpha=b)
        for x, label in [(92, "HISTORY"), (418, "ESTIMATE"), (592, "ERROR")]:
            g.text(x, 336, label, 19, "mono", MIST, "l" if x == 92 else "r", b)
        for i, (name, val) in enumerate(
            [("Random 100k", ride.sample_min), ("Full history", ride.estimated_min)]
        ):
            y = 385 + 59 * i
            c = ICE if abs(val - ride.actual_min) <= 5 else WHITE
            b = enter(t, q[3] + 0.36 + 0.38 * i) * a
            g.text(92, y, name, 26, "sans", c, alpha=b)
            g.text(418, y, f"{val:.2f} min", 25, "sans", c, "r", b)
            g.text(592, y, f"{abs(val - ride.actual_min):.2f} min", 25, "bold", c, "r", b)
    a = enter(t, q[4] - 0.15)
    if a:
        gain = 1 - v.runs["v4_full"].rmse / v.runs["v4_100k"].rmse
        net = v.full_vs_100k.net_5m
        first = v.at_1m_vs_100k.net_5m
        g.label(92, 78, f"TABPFN-4    /    {v.test_rows:,} TEST RIDES", a)
        g.text(89, 133, "Lowest error?", 56, "roman", alpha=a)
        g.text(89, 197, "Full history.", 62, "italic", GOLD, alpha=a)
        g.text(93, 286, f"RMSE fell {gain:.1%} vs. random 100k.", 27, "sans", alpha=a)
        b = enter(t, q[5] - 0.08)
        g.text(91, 377, f"1M captured {first / net:.0%}", 42, "bold", ICE, alpha=b)
        g.text(91, 444, "of the net drop in errors over 5 min.", 25, "sans", alpha=b)
        g.line([(93, 510), (539, 510)], WHITE, 6, 0.23 * b)
        g.line([(93, 510), (mix(93, 539, first / net * enter(t, q[5], 1.75)), 510)], ICE, 7, b)
        g.text(92, 537, f"{first} fewer at 1M  /  {net} fewer at full", 21, "mono", MIST, alpha=b)
    # A slow optical push after the wheels have stopped, anchoring on the cab.
    push = enter(t, q[4] - 1, duration - q[4] + 1)
    if not push:
        return g.im
    return g.im.resize(
        SIZE,
        Image.Resampling.BILINEAR,
        box=(48 * push, 24 * push, 1920 - 16 * push, 1080 - 12 * push),
    )
