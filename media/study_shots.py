"""From a single pickup to the test week, then back out to the fleet."""

from datetime import date

from city_lens import skyline
from feature_shots import beacon, overhead, route
from visuals import GOLD, GRID, ICE, MIST, WHITE, Page, enter, mix, points, rgb


def archive(v, t, q, duration):
    # Fly from the January records into the pickup and back out to the week.
    flight = enter(t, q[2] - 1, 2) * (1 - enter(t, q[4] - 1, 2))
    at_pickup = enter(t, q[2] - 0.22) * (1 - enter(t, q[4] - 0.5))
    g = overhead(
        t,
        1 + 0.75 * flight + 0.08 * enter(t, 0, 7),
        0.49 + 0.51 * flight,
        trip=(v.ride_example, t - q[2], at_pickup) if at_pickup else None,
    )
    a = 1 - enter(t, q[2] - 0.55)
    if a:
        g.label(90, 82, "NYC TLC     /     JANUARY 2024", a)
        g.text(85, 145, "Yellow cab records", 64, "roman", alpha=a)
        g.text(81, 282, f"{v.train_rows:,}", 96, "bold", GOLD, alpha=enter(t, 1, 1) * a)
        g.text(92, 413, "eligible training trips", 34, "roman", alpha=a * enter(t, 1.4))
        g.text(
            92,
            543,
            "Trips ended before Jan 25 at 00:00",
            24,
            "sans",
            MIST,
            alpha=a * enter(t, q[1] - 0.1),
        )
        # Twenty-four dates light up, one per training day. This is a calendar,
        # not a histogram of the (unequal) daily training counts.
        for day in range(24):
            x = 770 + (day % 6) * 67
            y = 183 + (day // 6) * 99
            p = enter(t, 0.17 * day, 0.59)
            g.text(
                x,
                y + 8 * (1 - p),
                f"{day + 1:02}",
                33,
                "mono",
                GOLD if p > 0.5 else MIST,
                "m",
                (0.25 + 0.75 * p) * a,
            )
            g.line([(x - 16, y + 52), (x - 16 + 32 * p, y + 52)], GOLD, 3, a * p)
    a = at_pickup
    if a:
        g.label(92, 73, "AT PICKUP", a)
        g.text(88, 126, "Time, weekday and zone", 57, "roman", alpha=a)
        g.text(
            1190,
            557,
            "Drop-off zone stands in for the stated destination.",
            25,
            "sans",
            MIST,
            "r",
            a * enter(t, q[3]),
        )
    a = enter(t, q[4] - 0.22)
    if a:
        g.label(90, 70, "JANUARY 2024    /    TEST WEEK", a)
        g.text(86, 124, "The same rides for every model", 56, "roman", alpha=a)
        # Each row is a day, each little point 100 sampled rides.
        for i, day in enumerate(v.test_days):
            y = 235 + 52 * i
            p = enter(t, q[4] + 0.22 * i - 0.25, 0.8)
            g.text(
                90,
                y - 10,
                date.fromisoformat(day).strftime("Jan %d"),
                23,
                "mono",
                MIST,
                alpha=a * p,
            )
            for j in range(v.rows_per_day // 100):
                g.dot(215 + 13 * j, y, 4.1, ICE, a * enter(p, j / 45, 0.1))
        b = enter(t, q[5] - 0.15)
        g.text(821, 293, f"{v.test_rows:,}", 81, "bold", ICE, alpha=b)
        g.text(828, 403, "test rides", 39, "roman", alpha=b)
        g.text(830, 490, f"7 days  ×  {v.rows_per_day:,} rides", 24, "sans", MIST, alpha=b)
    return g.im


def routes(v, t, q, duration):
    a = 1 - enter(t, q[1] - 0.51)
    if t < q[1]:
        g = overhead(
            54 + t, 1.9 - 0.33 * enter(t, 0, q[1]), 0.95, trip=(v.ride_example, 1.39 * t, a)
        )
        g.label(90, 78, "TRIP HISTORY    /    DIRECTION MATTERS", a)
        g.text(86, 130, "How often did this pair occur?", 57, "roman", alpha=a)
        return g.im
    g = Page(skyline(54 + t))
    a = enter(t, q[1] - 0.24) * (1 - enter(t, q[3] - 0.58))
    if a:
        g.label(90, 79, f"1–9 PRIOR TRIPS    /    {v.rare.n_pairs} TEST RIDES", a)
        g.text(86, 137, "The largest gain per ride", 61, "roman", alpha=a)
        g.text(90, 238, "Mean absolute error in minutes", 24, "sans", MIST, alpha=a)
        for i, (label, val, c) in enumerate(
            [
                ("Random 100k", v.rare.reference_mae, WHITE),
                ("Full history", v.rare.candidate_mae, GOLD),
            ]
        ):
            p = enter(t, q[1] + i * 1.84, 1.3)
            y = 355 + 102 * i
            g.text(92, y - 14, label, 27, "sans", c, alpha=a)
            head = route(g, [(321, y), (321 + val * 56, y)], p, c, 7, a)
            beacon(g, *head, c, a)
            g.text(1149, y - 28, f"{val:.2f}", 55, "bold", c, "r", a * enter(p, 0.5, 0.5))
        g.text(
            91,
            557,
            f"{v.rare.gain_min:.2f} minutes closer on average",
            38,
            "italic",
            GOLD,
            alpha=a * enter(t, q[2] + 2.1),
        )
    a = enter(t, q[3] - 0.18)
    if a:
        g.label(90, 72, "1–9 PRIOR TRIPS   /   RANDOM 100k → FULL HISTORY", a)
        g.text(86, 125, "Lower error on all seven days", 56, "roman", alpha=a)
        g.text(90, 203, "Reduction in mean absolute error, minutes", 23, "sans", MIST, alpha=a)
        g.line([(94, 512), (1194, 512)], MIST, 2, a)
        g.text(66, 501, "0", 23, "mono", MIST, alpha=a)
        for i, (day, n, gain) in enumerate(v.rare_by_day):
            x = 175 + 154 * i
            p = enter(t, q[3] + 0.19 * i - 0.1, 0.82)
            y = 512 - 68 * gain * p
            g.line([(x, 512), (x, y)], GOLD, 4, a * 0.69)
            beacon(g, x, y, GOLD, a * p)
            g.text(x, y - 55, f"{gain:.2f}", 31, "bold", WHITE, "m", p * a)
            g.text(x, 539, date.fromisoformat(day).strftime("Jan %d"), 24, "sans", WHITE, "m", a)
            g.text(x, 581, f"{n} rides", 19, "mono", MIST, "m", a)
    return g.im


def fleet(v, t, q, duration):
    g = overhead(73 + t, 1 + 1.2 * (1 - enter(t, 0, 4.8)), 0.65 - 0.25 * enter(t, 3, 3))
    a = 1 - enter(t, q[2] - 0.55)
    if a:
        g.label(90, 122, "100+ PRIOR TRIPS", a, ICE)
        g.text(84, 198, f"{v.common.n_pairs / v.test_rows:.1%}", 100, "bold", ICE, alpha=a)
        g.text(88, 330, "of the week’s rides", 48, "roman", alpha=a)
        g.text(90, 438, f"{v.common.n_pairs:,} of {v.test_rows:,}", 31, "sans", alpha=a)
        g.text(90, 508, "Each dot represents 100 rides", 22, "sans", MIST, alpha=a)
        # The same hundred-ride unit as the seven-day shot. Clip the last
        # partially filled dot so the graphic never rounds the group up.
        zoom = mix(1.32, 1, enter(t, 0, 1.8))
        for i in range(v.test_rows // 100):
            row, col = divmod(i, 20)
            x = 888 + (col - 9.5) * 28 * zoom
            y = 352 + (row - 6.5) * 28 * zoom
            f = enter(t, i * 0.006, 0.35) * a
            share = min(1, max(0, (v.common.n_pairs - i * 100) / 100))
            g.dot(x, y, 8 * zoom, GRID, f)
            if share == 1:
                g.dot(x, y, 8 * zoom, ICE, f)
            elif share:
                g.d.pieslice(
                    points([(x - 8 * zoom, y - 8 * zoom), (x + 8 * zoom, y + 8 * zoom)]),
                    -90,
                    -90 + 360 * share,
                    (*rgb(ICE), round(255 * f)),
                )
    else:
        _weighted(g, v, t, q)
    return g.im


def _weighted(g, v, t, q):
    a = enter(t, q[2] - 0.22)
    w = enter(t, q[4] - 0.16, 0.86)
    g.label(88, 73, "MAE REDUCTION    /    RANDOM 100k → FULL HISTORY", a)
    g.text(85, 124, "Which routes matter most?", 56, "roman", alpha=a)
    for x, title in [(90, "Prior trips"), (246, "Rides"), (395, "Gain per ride")]:
        g.text(x, 234, title, 23, "sans", MIST, alpha=a)
    for i, (val, name, c) in enumerate(
        [
            (f"{v.rare.gain_min:.2f} min", "1–9 prior trips", GOLD),
            (f"{v.common.gain_seconds:.1f} s", "100+ prior trips", ICE),
        ]
    ):
        alpha = enter(t, q[2 + i] - 0.03) * (1 - enter(t, q[4] - 0.47, 0.37))
        g.text(842, 246 + 150 * i, name, 25, "sans", MIST, alpha=alpha)
        g.text(839, 295 + 150 * i, val, 48, "bold", c, alpha=alpha)
    g.text(817, 234, "Contribution to the mean", 23, "sans", MIST, alpha=w)
    groups = [
        ("0", v.unseen, v.unseen_contrib_s, MIST),
        ("1–9", v.rare, v.rare_contrib_s, GOLD),
        ("10–99", v.mid, v.mid_contrib_s, MIST),
        ("100+", v.common, v.common_contrib_s, ICE),
    ]
    for i, (label, group, weighted, c) in enumerate(groups):
        y = 312 + 72 * i
        p = enter(t, q[2] + i * 0.22, 1.1)
        g.text(92, y - 12, label, 26, "bold", c, alpha=a)
        g.text(320, y - 12, f"{group.n_pairs:,}", 25, "mono", c, "r", a)
        gain = group.gain_seconds
        for x, portion, val, f, fmt in [
            (395, gain / 130, gain, p * a, ".1f"),
            (817, weighted / 2.6, weighted, w, ".2f"),
        ]:
            g.line([(x, y), (x + 218, y)], GRID, 9, f)
            g.line([(x, y), (x + 218 * portion * f, y)], c, 9, f)
            g.text(x + 357, y - 11, f"{val:{fmt}} s", 26, "bold", c, "r", f)
    g.text(90, 585, "Per ride × share of rides", 24, "italic", MIST, alpha=w)
    g.text(1175, 579, f"All rides: {v.overall_gain_s:.2f} s", 30, "bold", WHITE, "r", w)
