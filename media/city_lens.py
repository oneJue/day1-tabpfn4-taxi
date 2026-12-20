"""Continuous side-tracking shot. The skyline is illustrative, not a GPS trace."""

from functools import cache
from math import exp, sin
from random import Random

import numpy as np
from cab import taxi
from PIL import Image, ImageDraw, ImageFilter, ImageOps
from visuals import SCALE, SIZE, ease, mix, rgb

W, H = SIZE


def _ramp(w, h, stops):
    marks, hues = zip(*stops)
    return (
        np.stack([np.interp(np.arange(h), marks, col) for col in zip(*map(rgb, hues))], 1)
        .astype("f")[:, None, :]
        .repeat(w, axis=1)
    )


def _image(arr):
    return Image.fromarray(np.uint8(np.clip(arr, 0, 255)))


@cache
def _halo(rx, ry, color):
    y, x = np.ogrid[-1 : 1 : complex(ry * 2), -1 : 1 : complex(rx * 2)]
    rr = (x * x + y * y) ** 0.5
    return Image.new("RGB", (2 * rx, 2 * ry), color), _image(255 * np.maximum(0, 1 - rr) ** 3)


def light(im, x, y, rx, ry, col):
    glow, alpha = _halo(rx, ry, col)
    im.paste(glow, (round(x - rx), round(y - ry)), alpha)


def _sky(w, h, late):
    colors = (
        ("#07142C", "#1C355A", "#515780", "#B36775", "#FE9870")
        if late
        else ("#131F44", "#43517B", "#BC7880", "#FC9B67", "#FFF1A9")
    )
    sky = _ramp(w, h, zip((0, 178, 310, 401, 532), colors))
    y, x = np.ogrid[:h, :w]
    glow = np.exp(-(((x - 1260) / 490) ** 2) - ((y - 460) / 290) ** 2)
    sky += glow[:, :, None] * np.array((54, 30, 12) if late else (105, 51, 27))
    rng = np.random.default_rng(104)
    # Broad cloud shadows give way to thinner streaks near the horizon.
    for ratio in (1, 2, 4, 8, 16):
        noise = Image.fromarray(rng.normal(size=(9 * ratio, 14 * ratio)).astype("f")).resize(
            (w, h), Image.Resampling.BICUBIC
        )
        fog = np.asarray(noise) + 0.3 * np.sin(x / 156 + y / 38)
        sky += fog[:, :, None] * (13 - 10 * y / h)[:, :, None] / ratio**0.78
    sky += rng.normal(0, 2, (h, w, 1))
    im = _image(sky)
    r = Random(92)
    d = ImageDraw.Draw(im, "RGBA")
    for _ in range(220):
        x = r.randrange(w)
        y = r.randrange(295)
        d.ellipse((x, y, x + 1, y + 1), (231, 239, 255, r.randrange(15, 150 if late else 77)))
    if not late:
        light(im, 1250, 412, 195, 195, "#FFE49D")
        d.ellipse((1196, 358, 1304, 466), "#FFF5C3")
    for _ in range(100):
        x = r.randrange(w)
        y = r.randint(205, 461)
        d.line(
            (x, y, x + r.randint(20, 280), y - r.randint(0, 4)),
            (252, 189, 140, r.randint(7, 62)),
            r.randint(1, 3),
        )
    return im


def _tower(d, r, x, base, w, h, layer, style=0):
    y = base - h
    face, shade = [
        ("#A06168", "#915568"),
        ("#594967", "#483D5F"),
        ("#2B3452", "#192640"),
        ("#131D37", "#0C172D"),
    ][layer]
    glass = r.choice(["#587093", "#464E71", "#43415A", "#3C465D"])
    side = r.uniform(0.18, 0.42)
    mid = x + round(w * side)
    d.rectangle((x, y, x + w, base), shade)
    d.rectangle((x, y, mid, base), face)
    if style == 1 and x % 3 == 0:
        for k in range(1, 4):
            d.rectangle(
                (x + int(w * k * 0.115), y - 9 * k, x + w - int(w * k * 0.115), y - 9 * (k - 1)),
                face,
            )
        d.line((x + w // 2, y - 47, x + w // 2, y - 27), face, 2)
    elif style == 1:
        # Sloping glass crowns and rooftop equipment break up the skyline.
        peak = x if x % 2 else x + w
        d.polygon([(x, y), (peak, y - w // 3), (x + w, y)], shade)
        d.line((peak, y - w // 3, x + w - (peak - x), y), glass, 2)
        d.rectangle((x + 5, y - 7, x + w // 2, y), face)
    elif style == 2:
        d.rectangle((x + 3, y - 8, x + w // 2, y), shade)
        for dx in (6, 12):
            d.line((x + dx, y - 21, x + dx, y), shade, 2)
    elif style == 3:
        d.line((x + 1, y, x + w, y), "#EE9981", 2)
    if not layer:
        return
    # Regular bays, irregular occupancy. Neighbouring floors share a light color.
    step = r.randrange(5 + layer, 9 + layer)
    strip = style == 3
    for j in range(y + 4, base - 4, step):
        lit = r.random() ** 2 * 0.61
        tone = r.choice(["#FEC282", "#FFAA60", "#FFD499", "#9AB9D0", "#FFE6BF"])
        if strip:
            d.line((x + 1, j, x + w - 1, j), glass, 2)
        for i in range(x + 3, x + w - 3, step - 2):
            if r.random() < lit:
                c = tone
            elif r.random() < 0.42:
                c = glass
            else:
                continue
            d.rectangle((i, j, i + (step // 2 if strip else step // 3), j + step // 3), c)
    if layer == 2:
        d.line((x, y, x, base), "#A97175")


def _spire(im, x):
    d = ImageDraw.Draw(im)
    # Stepped Art Deco crown in the clear part of the skyline.
    for w, y, yb in [
        (68, 322, 555),
        (47, 235, 341),
        (35, 216, 235),
        (29, 202, 216),
        (20, 180, 202),
        (11, 161, 180),
        (6, 135, 161),
    ]:
        d.rectangle((x - w, y, x + w, yb), "#19233D")
        d.rectangle((x - w, y, x - w * 0.42, yb), "#594867")
        for i in range(x - w + 3, x + w, 6):
            d.line((i, y + 1, i, yb), "#FFB974" if y < 235 else "#424864", 2)
            if y >= 235:
                for j in range(y + 5, yb - 2, 8):
                    if (i * 7 + j * 17 + i * j * 23) % 53 < 20:
                        d.line((i, j, i, min(j + 4, yb)), "#F4B077", 2)
        d.line((x - w, y, x + w, y), "#FFE2A4", 2)
    d.line((x, 81, x, 135), "#131832", 3)
    d.line((x, 111, x, 134), "#FFCF90", 2)
    light(im, x, 82, 20, 20, "#F65543")
    d.ellipse((x - 2, 80, x + 2, 84), "#FFF5D7")


def _bridge(im):
    d = ImageDraw.Draw(im)
    stone = "#14203A"
    for center, base, w in ((93, 548, 53), (727, 548, 31)):
        top = base - w * 4
        for sign in [-1, 1]:
            edge = center + sign * w * 0.72
            d.line((edge, top, edge, base), stone, int(w * 0.6))
        d.rectangle((center - w, top, center + w, top + w * 0.56), stone)
        d.rectangle((center - w - 4, top - 4, center + w + 4, top + 1), stone)
        d.polygon(
            [
                (center - w, top + 2),
                (center, top + w * 0.52),
                (center + w, top + 2),
                (center + w, top + w * 1.6),
                (center, top + w * 0.74),
                (center - w, top + w * 1.6),
            ],
            stone,
        )
        d.line((center, top - 29, center, top), stone, 2)
        d.polygon([(center, top - 29), (center + 20, top - 26), (center, top - 21)], "#CA5845")
    for x0, x1, a, b, bend in [
        (-260, 93, 372, 335, 83),
        (93, 727, 335, 422, 58),
        (727, 986, 422, 485, 22),
    ]:
        for x in range(x0, x1 + 1, 3):
            p = (x - x0) / (x1 - x0)
            y = round(mix(a, b, p) + 4 * p * (1 - p) * bend)
            deck = round(467 + 0.023 * x)
            d.line((x, y, x + 3, y), stone, 4)
            if (x - x0) % 12 == 0:
                d.line((x, y, x, deck), stone, 1)
            if (x - x0) % 18 == 0:
                d.ellipse((x - 1, y - 3, x + 1, y - 1), "#FFCE85")
            d.line((x, deck, x + 3, deck), stone, 13)
            if (x - x0) % 21 == 0:
                d.line((x, deck - 7, x + 4, deck - 7), "#FFB068", 2)


@cache
def _panorama(late):
    w, h = 2620, 552
    r = Random(441)
    im = _sky(w, h, late)
    for layer in range(4):
        d = ImageDraw.Draw(im)
        x = -26
        while x < w:
            width = r.randint(23, 77) + layer * 6
            height = r.randint(42, (168, 144, 178, 83)[layer])
            if layer == 2 and x > 1000 and r.random() < 0.47:
                height += r.randint(20, 122)
            if x < 925:
                height = int(height * 0.62)
            _tower(d, r, x, h, width, height, layer, r.randrange(4))
            x += width + r.randint(-10, 6)
        if layer == 1:
            _spire(im, 1540)
        if layer == 2:
            _bridge(im)
        if layer < 3:
            im = Image.blend(
                im,
                Image.new("RGB", im.size, "#FFC093" if not late else "#624E74"),
                (0.11, 0.06, 0.03)[layer],
            )
    if not late:
        # Scatter the setting sun through the distant buildings, before the
        # water reflection is made. The near rail and cab stay in silhouette.
        light(im, 1246, 398, 362, 206, "#F7A170")
        light(im, 1249, 394, 131, 113, "#FFF5BD")
    for x in range(13, w, 41):
        light(im, x, 535 + r.randrange(-6, 4), 15, 12, r.choice(["#FFC279", "#FFA864", "#6CA7E8"]))
    water = ImageOps.flip(im.crop((0, h - 155, w, h))).filter(ImageFilter.BoxBlur(1.25))
    arr = np.asarray(water).astype("f")
    for i in range(len(arr)):
        arr[i] = np.roll(arr[i], r.randrange(-4 - i // 18, 4 + i // 18), axis=0) * r.uniform(
            0.42, 0.85
        )
    water = _image(arr + [4, 7, 23])
    d = ImageDraw.Draw(water)
    for _ in range(1850):
        x = r.randrange(w)
        y = r.randrange(155)
        d.line(
            (x, y, x + r.randrange(2, 15), y),
            r.choice(("#354468", "#182444", "#182444", "#865466", "#DC9069")),
        )
    result = Image.new("RGB", (w, 707))
    result.paste(im)
    result.paste(water, (0, h))
    if late:
        result = Image.blend(result, Image.new("RGB", result.size, "#061335"), 0.18)
    return result.filter(ImageFilter.GaussianBlur(0.91))


@cache
def _soft_background():
    return _panorama(False).filter(ImageFilter.GaussianBlur(6.5))


@cache
def _street():
    # Tile twice so the horizontal crop can travel without a seam.
    r = Random(82)
    w = 2260
    arr = _ramp(
        w,
        383,
        [
            (0, "#0A1428"),
            (36, "#293049"),
            (55, "#40425A"),
            (118, "#262C46"),
            (310, "#12172B"),
            (382, "#050C1D"),
        ],
    )
    rng = np.random.default_rng(497)
    arr += rng.normal(0, 3, (383, w, 1))
    im = _image(arr)
    d = ImageDraw.Draw(im, "RGBA")
    for _ in range(2800):
        x = r.randrange(w)
        y = r.randrange(383)
        d.line((x, y, x + r.randint(3, 74), y), (171, 160, 176, r.randrange(5, 39)))
    for y in (28, 208):
        for x in range(0, w, 565):
            d.rectangle((x, y, x + 226, y + (3 if y < 40 else 8)), (255, 211, 161, 86))
    tile = Image.new("RGB", (w * 2, 383))
    tile.paste(im)
    tile.paste(im, (w, 0))
    return tile.filter(ImageFilter.GaussianBlur(1.3))


@cache
def _vignette():
    y, x = np.ogrid[-1 : 1 : complex(H), -1 : 1 : complex(W)]
    return _image(32 * (x * x + y * y) ** 1.65)


def avenue(t, late=False):
    """The camera first catches the cab and then follows it across the frame."""
    # Integrate speed: start from rest, or ease to a stop on the return.
    if late:
        travel = t - max(0, t - 7) ** 2 / 12 if t < 13 else 10
        speed = max(0, 1 - max(0, t - 7) / 6)
    else:
        speed = 1 - exp(-t / 1.4)
        travel = t - 1.4 * speed
    distance = travel * 745
    panorama = _panorama(late)
    offset = 18 * travel + (237 if late else 0)
    focus = 1 if late else ease((t - 0.35) / 2.65)
    if focus < 1:
        panorama = Image.blend(_soft_background(), panorama, focus)
    im = Image.new("RGB", SIZE)
    # At tracking speed the horizon travels less than a pixel per frame.
    im.paste(panorama.resize((W, 697), Image.Resampling.BILINEAR, box=(offset, 0, offset + W, 697)))
    road = _street()
    im.paste(road, (-(round(distance * 1.3) % (road.width // 2)), 697))
    d = ImageDraw.Draw(im, "RGBA")
    # A river boat continues past the stationary taxi after drop-off.
    bx = round(1280 - offset + 39 * t) if late else round(978 - offset - 15 * t)
    by = 583 + round(1.3 * sin(t * 2))
    d.polygon([(bx - 39, by), (bx + 38, by), (bx + 33, by + 7), (bx - 34, by + 7)], "#101D32")
    d.rectangle((bx - 29, by - 9, bx + 22, by), "#834F46")
    for dx in range(-25, 23, 8):
        d.line((bx + dx, by - 5, bx + dx + 4, by - 5), "#FFD48B", 4)
    d.line((bx + 7, by - 9, bx + 7, by - 21), "#122339", 2)
    light(im, bx + 7, by - 22, 10, 9, "#FFB069")
    for y, h, col in [
        (601, 5, "#111C32"),
        (606, 4, "#3A3243"),
        (654, 5, "#11172A"),
        (676, 19, "#101A30"),
        (694, 3, "#8C6063"),
    ]:
        d.rectangle((0, y, W, y + h), col)
    for x in range(-round(distance * 0.48) % 107 - 107, W, 107):
        d.rectangle((x, 602, x + 5, 676), "#0C182C")
    # Pools of light pass at the speed of the rail, slower than the road.
    lamp = 85 - distance * 0.48 % 1230
    for i in range(-1, 3):
        x = round(lamp + i * 1230)
        d.line((x, 685, x, 244), "#0A1426", 12)
        d.line((x - 4, 250, x + 38, 210, x + 105, 210), "#0A1426", 7)
        d.rounded_rectangle((x + 71, 202, x + 126, 219), 8, "#10192B")
        light(im, x + 99, 222, 105, 110, "#FFBC74")
        light(im, x + 99, 223, 45, 36, "#FFE491")
        d.line((x + 82, 217, x + 119, 217), "#FFFFDD", 6)
        light(im, x + 96, 779, 143, 174, "#865654")
        for j in range(7):
            y = 720 + 23 * j
            d.line(
                (x + 20, y, x + 120 + 20 * sin(j + travel * 11), y), (241, 177, 135, 49 - 5 * j), 2
            )
    x = 548 + 232 * ease(t / 4) + 80 * ease((t - 6) / 7) if not late else 893 + 56 * ease(t / 13)
    width = 870 - 316 * ease(t / 4) + 30 * sin(0.51 * t) if not late else 505 + 30 * ease(t / 11)
    road_y = 578 - 21 * ease(t / 5) if not late else 565
    # Headlight scatter, contact and reflection all move with the same axle.
    light(im, (x + width * 0.6) * SCALE, (road_y - 13) * SCALE, 260, 46, "#AB8870")
    taxi(im, x, road_y, width, distance, t, speed, lamp + 99)
    for dx, dy, rx, ry, col in (
        (-0.476, 0.167, 61, 36, "#F53C25"),
        (0.452, 0.146, 80, 40, "#FFF5C7"),
        (-0.075, 0.317, 21, 15, "#FFF7DD"),
    ):
        cx = (x + width * dx) * SCALE
        cy = (road_y - width * dy) * SCALE
        light(im, cx, cy, rx, ry, col)
        if dy < 0.16:
            light(im, cx, cy, 165, 5, "#FFEEB7")
    # Out-of-focus foreground at the very foot of the picture.
    for xx in range(-round(distance * 1.85) % 894 - 894, W, 894):
        light(im, xx, 1052, 186, 30, "#5F3B31")
    im.paste("#060D21", (0, 0, W, H), _vignette())
    return im


@cache
def _night():
    """The same skyline, reframed low enough to leave room for the graph."""
    city = _panorama(True)
    canvas = Image.new("RGB", (city.width, H), "#08142A")
    canvas.paste(city, (0, H - city.height))
    y = np.arange(H)
    shade = np.interp(y, [0, 375, 630, 820, 1080], [255, 219, 176, 165, 114])
    canvas.paste(
        "#08142A",
        (0, 0, *canvas.size),
        Image.fromarray(np.uint8(shade[:, None])).resize(canvas.size),
    )
    return canvas


def skyline(t):
    x = 328 + 318 * sin(0.052 * t - 0.96)
    im = _night().resize(SIZE, Image.Resampling.BILINEAR, box=(x, 0, x + W, H))
    # Passing traffic along the far embankment.
    for i in range(23):
        xx = (i * 361 + (-1 if i % 3 == 0 else 1) * (21 + i % 7) * t) % (W + 48) - 24
        light(im, xx, 912 + i % 5, 9, 5, "#DEA75C" if i % 3 else "#C55744")
    return im
