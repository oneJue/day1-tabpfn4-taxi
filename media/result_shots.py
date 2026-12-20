"""One effect per comparison: trace a curve, change the sample, cross a line, race clocks."""

from math import cos, sin, tau

from city_lens import skyline
from feature_shots import beacon, overhead, route
from travel_shots import _ride
from visuals import CORAL, GOLD, GRID, ICE, MIST, WHITE, Page, clamp, enter


def scale(v, t, q, duration):
    if t < q[3]:
        return _curve(v, t, q)
    if t >= q[7]:
        g = _ride(t - q[7] + 5, 1)
        g.text(85, 142, "Which routes", 74, "roman")
        g.text(85, 228, "benefited most?", 74, "italic", GOLD)
        return g.im
    g = overhead(22 + t, 1 + 0.38 * enter(t, q[3], 6), 0.56)
    a = 1 - enter(t, q[6] - 0.5, 0.48)
    if a:
        latest = v.runs["v4_recent100k"]
        random = v.runs["v4_100k"]
        g.label(90, 74, f"FIXED BUDGET    /    {random.tokens:,} TOKENS EACH", a)
        g.text(85, 125, "Which 100,000 trips?", 62, "roman", alpha=a)
        # Each tile is a day. Only the applicable days light up; their height
        # does not encode how many rides were sampled.
        scores = enter(t, q[5] - 0.35, 0.95)
        for i, (name, run, c) in enumerate([("Latest", latest, CORAL), ("Random", random, ICE)]):
            y = 307 + 117 * i
            g.text(91, y - 17, name, 32, "bold", c, alpha=a)
            for day in range(24):
                x = 309 + day * (34 - 9 * scores)
                selected = day == 23 or i == 1
                p = enter(t, q[3] + 0.21 + i * 0.99 + day * 0.073, 0.4) if selected else 0
                g.line([(x, y - 24), (x, y + 24)], GRID, 17, a)
                g.line([(x, y - 24), (x, y + 24)], c, 17, a * p)
            g.text(1186, y - 19, f"{run.mae:.3f} min", 37, "bold", c, "r", scores * a)
        g.text(309, 487, "Jan 1", 20, "mono", MIST, "m", a)
        g.text(309 + 23 * (34 - 9 * scores), 487, "Jan 24", 20, "mono", MIST, "m", a)
        g.text(1186, 220, "Mean absolute error", 23, "sans", MIST, "r", scores * a)
        g.text(
            90,
            560,
            f"Sampling across 24 days cut MAE by {v.random_vs_recent.gain_seconds:.0f} seconds.",
            35,
            "italic",
            ICE,
            alpha=a * enter(t, q[5] + 2.7),
        )
    if t >= q[6] - 0.25:
        a = enter(t, q[6] - 0.25)
        g.label(88, 82, "MEAN ABSOLUTE ERROR    /    SAME TEST WEEK", a)
        g.text(85, 140, "Changing the sample mattered more.", 56, "roman", alpha=a)
        for i, (label, val, c) in enumerate(
            [
                ("Latest 100k → random 100k", v.random_vs_recent.gain_seconds, ICE),
                ("Random 100k → full history", v.overall_gain_s, GOLD),
            ]
        ):
            y = 314 + i * 158
            g.text(92, y - 38, label, 28, "sans", alpha=a)
            head = route(
                g, [(94, y + 35), (94 + val * 21, y + 35)], enter(t, q[6] + i * 0.88, 1.3), c, 7, a
            )
            beacon(g, *head, c, a)
            g.text(
                1183,
                y - 15,
                (f"{val:.0f} s" if not i else f"{val:.1f} s"),
                62,
                "bold",
                c,
                "r",
                a * enter(t, q[6] + i * 0.88 + 0.15),
            )
    return g.im


def _curve(v, t, q):
    g = Page(skyline(t))
    runs = [v.runs[key] for key in ["v4_100k", "v4_1m", "v4_full"]]
    gain = 1 - runs[2].rmse / runs[0].rmse
    g.label(89, 71, f"TABPFN-4     /     {v.test_rows:,} TEST RIDES")
    g.text(85, 124, "Root mean squared error", 57, "roman")
    g.text(1185, 143, "minutes   ·   lower is better", 23, "sans", MIST, "r")

    # Both axes are numeric; points are the three measured runs, not extrapolations.
    def x(rows):
        return 171 + 925 * (rows - runs[0].rows) / (runs[2].rows - runs[0].rows)

    def y(error):
        return 473 - (error - 5.1) * 690

    pts = [(x(r.rows), y(r.rmse)) for r in runs]
    for val in [5.1, 5.2, 5.3, 5.4]:
        g.line([(145, y(val)), (1168, y(val))], GRID, 1, 0.82)
        g.text(108, y(val) - 10, f"{val:.1f}", 19, "mono", MIST, "r")
    focus = enter(t, q[2] - 0.19)
    for i, ((xx, yy), run, name) in enumerate(
        zip(pts, runs, ["Random 100k", "Random 1M", "Full · 2.21M"])
    ):
        p = 1 if i == 0 else enter(t, 1.25 + 2.35 * (i - 1), 2.35)
        col = GOLD if i == 1 and focus > 0.5 else ICE
        if i:
            route(g, [pts[i - 1], (xx, yy)], p, ICE, 4)
        g.line([(xx, yy), (xx, 498)], MIST, 1, p * 0.6)
        beacon(g, xx, yy, col, enter(p, 0.8, 0.2))
        g.text(xx, yy - 59, f"{run.rmse:.3f}", 34, "bold", col, "m", enter(p, 0.73, 0.26))
        g.text(xx, 516, name, 27, "bold", WHITE, "m")
        g.text(xx, 564, f"{run.seconds:.1f} s batch", 21, "mono", MIST, "m")
    g.text(1138, 275, f"↓ {gain:.1%}", 53, "bold", GOLD, "r", enter(t, 6.35))
    return g.im


def _clock(g, cx, cy, radius, frac, color, reveal):
    for i in range(60):
        a = tau * i / 60
        g.line(
            [
                (cx + (radius + d) * sin(a), cy - (radius + d) * cos(a))
                for d in (11, 21 if i % 5 == 0 else 16)
            ],
            MIST,
            2,
            0.46 * enter(reveal, i / 70, 0.14),
        )
    pts = [(cx + radius * sin(tau * i / 180), cy - radius * cos(tau * i / 180)) for i in range(181)]
    g.line(pts, GRID, 6, enter(reveal, 0, 0.32))
    x, y = route(g, pts, frac, color, 7)
    beacon(g, x, y, color)


def _window(v, t, q):
    g = Page(skyline(88 + t))
    g.label(88, 71, "ABSOLUTE ERROR    /    FIVE-MINUTE TARGET")
    if t < q[1]:
        g.text(85, 150, "How close is close enough?", 61, "roman")
        g.line([(113, 372), (1167, 372)], GRID, 7)
        half = 263.5 * enter(t, 0, 1.55)
        g.line([(640 - half, 372), (640 + half, 372)], ICE, 16)
        for i in range(-10, 11):
            x = 640 + 52.7 * i
            g.line([(x, 353), (x, 391)], WHITE, 2, 1 if i % 5 == 0 else 0.42)
            if i % 5 == 0:
                g.text(x, 425, f"{i:+d}" if i else "0", 28, "mono", WHITE, "m")
        g.text(640, 279, "Within five minutes", 34, "bold", ICE, "m", enter(t, 0.86))
        g.text(640, 540, "Predicted minus actual duration, in minutes", 26, "sans", MIST, "m")
        return g.im
    last = t >= q[2]
    pair = v.full_vs_1m if last else v.full_vs_100k
    start = q[2] if last else q[1]
    g.text(84, 135, ("1M" if last else "Random 100k") + " → full history", 56, "roman")
    g.text(336, 229, "Outside", 21, "mono", MIST, "m")
    g.text(557, 229, "Inside", 21, "mono", MIST, "m")
    g.line([(437, 236), (437, 517)], MIST, 2, 0.62)
    g.text(437, 550, "5 min", 22, "mono", MIST, "m")
    for i, (val, desc, col) in enumerate(
        [(pair.entered_5m, "entered", ICE), (pair.left_5m, "left", CORAL)]
    ):
        y = 302 + 135 * i
        p = enter(t, start + 0.24 + 0.8 * i, 1.28)
        g.text(90, y - 27, val, 48, "bold", col, alpha=p)
        g.text(92, y + 34, desc, 24, "sans", MIST)
        # Direction encodes movement into or out of tolerance, not duration.
        xa, xb = (255, 646) if i == 0 else (646, 255)
        head = route(g, [(xa, y), (xb, y)], p, col, 5)
        if p:
            dx = 15 if i else -15
            g.line([(head[0] + dx, y - 12), head, (head[0] + dx, y + 12)], col, 5)
    a = enter(t, q[4] - 0.38 if last else start + 2.15)
    g.text(937, 258, pair.net_5m, 109, "bold", GOLD, "m", a)
    g.text(937, 405, "fewer misses", 44, "roman", WHITE, "m", a)
    g.text(937, 475, "net change", 24, "sans", MIST, "m", a)
    return g.im


def budget(v, t, q, duration):
    if t < q[5]:
        return _window(v, t, q)
    b = v.benchmark
    if t < q[6]:
        g = overhead(93 + t, 1.1, 0.64)
        first, full = v.runs["v4_1m"], v.runs["v4_full"]
        g.label(90, 78, "TABPFN-4   /   FIT + BATCH PREDICTION")
        g.text(
            85,
            132,
            f"{full.seconds - first.seconds:.1f} extra seconds for {v.full_vs_1m.net_5m} fewer misses",
            55,
            "roman",
        )
        for i, (title, run, col) in enumerate([("1M", first, ICE), ("Full history", full, GOLD)]):
            y = 305 + 126 * i
            g.text(90, y - 13, title, 32, "sans")
            route(
                g,
                [(317, y), (317 + 630 * run.seconds / full.seconds, y)],
                clamp((t - q[5]) / (2 * run.seconds / full.seconds)),
                col,
                10,
            )
            g.text(1180, y - 25, f"{run.seconds:.1f} s", 45, "bold", col, "r")
        g.text(
            91,
            551,
            f"{first.tokens:,} tokens in each run",
            30,
            "sans",
            MIST,
            alpha=enter(t, q[5] + 1.4),
        )
        return g.im
    g = Page(skyline(92 + t))
    g.label(90, 73, "SAME MILLION TRAINING TRIPS    /    TWO ESTIMATORS EACH")
    g.text(85, 125, "Same trips, different versions", 56, "roman")
    end = enter(t, q[10] - 0.6, 1.05)
    p = clamp((t - q[7]) / (q[9] - q[7] + 0.4))
    for x, name, sec, tokens, col in [
        (340, "TabPFN-4", b.v4_seconds, b.v4_tokens, ICE),
        (940, "TabPFN-3.5", b.v35_seconds, b.v35_tokens, GOLD),
    ]:
        y = 377
        ratio = sec / b.v35_seconds
        reveal = enter(t, q[6] + (0.31 if x == 940 else 0), 1.78)
        _clock(g, x, y, 108 + 19 * reveal + 6 * end, min(ratio, p), col, reveal)
        g.text(x, y - 21 - 38 * enter(t, q[7] - 0.48), name, 27, "sans", MIST, "m")
        g.text(
            x,
            y + 4,
            f"{sec:.1f} s",
            39,
            "bold",
            col,
            "m",
            enter(t, q[7] + ratio * (q[9] - q[7] + 0.4) - 0.2),
        )
        g.text(x, y + 186, f"{tokens:,} tokens", 23, "mono", col, "m", end)
    g.text(640, 372, "vs.", 38, "italic", MIST, "m", 1 - end)
    g.text(640, 558, f"One fit + {b.test_rows:,} predictions", 27, "sans", MIST, "m", 1 - end)
    g.text(640, 316, f"{b.speedup:.1f}×", 52, "bold", ICE, "m", end)
    g.text(640, 382, "as fast", 26, "sans", WHITE, "m", end)
    g.text(640, 438, f"{b.token_multiple:.0f}× the tokens", 23, "sans", GOLD, "m", end)
    return g.im
