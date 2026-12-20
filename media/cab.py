"""Cut the cab, its spinning wheels and its reflection from one original drawing."""

import math
from functools import cache

import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageFont, ImageOps
from visuals import FONTS, SCALE

# Body space: one unit is 1/1000th of the length of the car. Straight and
# cubic segments share end points, so trim and paint can follow the same curve.
AXLES = (193, 811)
RADIUS = 70


def _curve(start, *segments):
    path = [start]
    for seg in segments:
        if len(seg) == 2:
            path.append(seg)
            continue
        x, y = path[-1]
        a, b, c, d, e, f = seg
        for i in range(1, 25):
            t = i / 24
            p = 1 - t
            path.append(
                (
                    p**3 * x + 3 * p * p * t * a + 3 * p * t * t * c + t**3 * e,
                    p**3 * y + 3 * p * p * t * b + 3 * p * t * t * d + t**3 * f,
                )
            )
    return [(round(2 * x), round(2 * y)) for x, y in path]


@cache
def _body():
    im = Image.new("RGBA", (2040, 710))
    d = ImageDraw.Draw(im)

    def stroke(col, width, *path):
        d.line(_curve(*path), col, width=round(2 * width), joint="curve")

    def paint(col, *path):
        shape = _curve(*path)
        if isinstance(col, str):
            d.polygon(shape, col)
            return
        mask = Image.new("L", im.size)
        ImageDraw.Draw(mask).polygon(shape, 255)
        y = np.arange(im.height) / 2
        marks, hues = zip(*col)
        color = np.array([list(bytes.fromhex(h)) for h in hues]).T
        grad = np.stack([np.interp(y, marks, row) for row in color], axis=1)
        im.paste(Image.fromarray(grad.astype("uint8")[:, None, :]).resize(im.size), mask=mask)

    def label(x, y, text, size, col):
        face = ImageFont.truetype(str(FONTS / "DejaVuSans-Bold.ttf"), size * 2)
        d.text((2 * x, 2 * y), text, col, font=face, anchor="mm")

    # Lower sill and the wheel wells sit behind the cut-out metalwork.
    dark = "#0B1320"
    paint(
        dark,
        (25, 259),
        (64, 204),
        (946, 196),
        (990, 257),
        (963, 298),
        (736, 302),
        (280, 304),
        (43, 286),
    )
    upper = [
        (19, 169),
        (49, 155),
        (41, 139),
        (47, 132),
        (104, 129, 141, 122, 184, 107),
        (274, 66, 312, 42, 412, 39),
        (502, 35, 558, 47, 592, 64),
        (639, 87, 677, 116, 720, 142),
        (838, 151, 945, 167, 981, 205),
        (994, 219),
        (991, 237),
        (1002, 261),
        (998, 286),
    ]
    paint(
        [
            (38, "FFF1AC"),
            (58, "F6A319"),
            (114, "FFBF21"),
            (145, "FFE26D"),
            (162, "F4B000"),
            (179, "FFE071"),
            (185, "FFCB21"),
            (232, "F79306"),
            (271, "D86A0A"),
            (290, "F29C04"),
            (302, "683B20"),
        ],
        *upper,
        (941, 297, 906, 298, 889, 293),
        (886, 264),
        (880, 173, 744, 169, 735, 264),
        (731, 295),
        (273, 298),
        (269, 263),
        (257, 173, 126, 169, 117, 266),
        (112, 286),
        (71, 284, 36, 277, 21, 266),
        (12, 246),
        (12, 219),
        (25, 204),
    )
    stroke("#FFE8A0", 2.8, *upper[3:-4])
    # Shapes reflected along the doors, not a solid yellow silhouette.
    paint("#F8B211", (273, 189), (711, 188), (680, 204), (295, 201))
    paint("#CD5D0B", (271, 223), (316, 260), (698, 251), (753, 214), (728, 269), (289, 279))
    paint("#EC8404", (261, 210), (338, 243), (674, 237), (752, 216), (697, 253), (295, 259))
    stroke("#FFBA20", 2, (288, 264), (727, 254))
    stroke("#FFEFAC", 2.5, (88, 167), (210, 176, 571, 177, 847, 174))
    stroke("#BB6018", 1, (83, 172), (426, 184, 694, 174, 896, 178))
    stroke("#FFDD43", 3, (274, 284), (729, 277))
    stroke("#533225", 4, (272, 295), (732, 290))
    for ax in AXLES:
        stroke("#FFBC29", 4, (ax - 80, 275), (ax - 79, 166, ax + 75, 166, ax + 80, 272))
        stroke("#B85712", 2, (ax - 78, 274), (ax - 71, 172, ax + 72, 172, ax + 77, 274))
    # The glass is one continuous opening, split by pillars and rubber seals.
    window = [
        (202, 119),
        (261, 87, 322, 49, 409, 47),
        (501, 43, 545, 49, 601, 79),
        (646, 103, 672, 124, 700, 148),
        (664, 153, 382, 149, 230, 139),
        (202, 119),
    ]
    paint([(45, "7F9EAB"), (75, "345268"), (96, "22374C"), (147, "141927")], *window)
    paint("#405468", (495, 53), (542, 59), (581, 74), (513, 84))
    # Two profiles and the front seat headrest in silhouette.
    for x in (322, 560):
        paint(
            "#101A29",
            (x - 43, 141),
            (x - 34, 120),
            (x - 15, 114),
            (x - 23, 100, x - 23, 82, x - 6, 80),
            (x + 10, 77, x + 18, 82, x + 17, 95),
            (x + 22, 103),
            (x + 17, 104),
            (x + 14, 114),
            (x + 5, 116),
            (x + 8, 123),
            (x + 25, 130),
            (x + 39, 144),
        )
        stroke("#BE9B72", 1.2, (x + 14, 88), (x + 17, 96), (x + 22, 103))
        paint(
            "#0D1724",
            (x - 63, 137),
            (x - 65, 99),
            (x - 65, 92, x - 52, 88, x - 46, 96),
            (x - 41, 116),
            (x - 46, 120),
            (x - 41, 139),
        )
    paint("#50677A", (222, 113), (301, 69), (359, 57), (266, 133), (251, 132))
    paint("#43576B", (339, 60), (359, 58), (286, 121))
    paint("#35485A", (398, 51), (462, 50), (373, 129))
    paint("#080F1C", (430, 48), (459, 47), (473, 147), (430, 146))
    stroke("#9BACB1", 1.5, (464, 51), (478, 146))
    stroke(dark, 5, *window)
    stroke("#FFF1BC", 1.8, (213, 132), (280, 154), (719, 156))
    stroke(
        "#AE5716",
        1.5,
        (240, 145),
        (230, 162),
        (223, 182, 303, 225, 301, 280),
        (691, 275),
        (708, 207, 703, 181, 684, 158),
    )
    stroke("#864019", 1.6, (448, 153), (450, 184, 449, 236, 455, 278))
    for x in (267, 484):
        d.rounded_rectangle((x * 2, 338, x * 2 + 74, 355), 7, "#B86A18")
        d.rounded_rectangle((x * 2 + 4, 338, x * 2 + 74, 348), 5, "#FBD055")
        stroke("#FFEB8F", 1, (x + 3, 169), (x + 34, 169))
    paint(dark, (627, 151), (633, 128), (646, 121, 669, 130, 670, 143), (663, 152))
    stroke("#FFD540", 3, (634, 129), (646, 125, 659, 130, 665, 134))
    # Roof light, body identification and a short band of checks.
    paint(dark, (371, 41), (370, 35), (387, 31), (492, 31), (511, 37), (510, 41))
    paint("#FFF2BD", (383, 32), (390, 10), (395, 7), (473, 7), (483, 13), (492, 33))
    label(435, 21, "TAXI", 19, "#192438")
    d.ellipse((1030, 368, 1170, 508), dark)
    label(550, 221, "T", 56, "#FFB714")
    label(309, 207, "NYC", 18, dark)
    for i in range(18):
        x, y = 570 + i * 11, 444 + i % 2 * 11
        d.rectangle((x, y, x + 10, y + 10), dark)
    paint("#8F1827", (21, 167), (85, 165), (91, 169), (74, 192), (25, 196))
    stroke("#FF372B", 10, (24, 175), (79, 171), (69, 185), (28, 188))
    stroke("#FFDF9B", 3, (21, 175), (80, 170))
    paint("#673821", (891, 176), (950, 181, 975, 198, 983, 209), (939, 206), (912, 193))
    paint("#FFFCD5", (907, 182), (957, 186, 968, 198, 981, 203), (937, 199))
    stroke("#FFDE79", 3, (913, 192), (941, 206), (982, 209))
    paint(dark, (952, 242), (993, 237), (999, 270), (971, 268))
    stroke("#FCDB7D", 4, (965, 253), (986, 253))
    stroke("#FD9D42", 3, (24, 253), (81, 264))
    stroke("#FFCF42", 2, (891, 285), (997, 277))
    return im


@cache
def _wheel():
    im = Image.new("RGBA", (280, 280))
    d = ImageDraw.Draw(im)
    for r, c in [
        (140, "#100F19"),
        (133, "#252634"),
        (129, "#141725"),
        (105, "#0B0E19"),
        (97, "#819298"),
        (93, "#373D4C"),
        (88, "#101622"),
    ]:
        d.ellipse((140 - r, 140 - r, 140 + r, 140 + r), c)
    for i in range(5):
        angle = i * math.tau / 5

        def point(r, shift, angle=angle):
            return (140 + r * math.cos(angle + shift), 140 + r * math.sin(angle + shift))

        d.polygon([point(23, -0.3), point(91, -0.15), point(93, 0.14), point(30, 0.17)], "#697989")
        d.line([point(29, -0.25), point(91, -0.15)], "#CDD0C8", 3)
    for r, c in [(34, "#48515F"), (18, "#9FAAAF"), (15, "#2B3443")]:
        d.ellipse((140 - r, 140 - r, 140 + r, 140 + r), c)
    return im


@cache
def _reflection():
    im = ImageOps.flip(_body()).resize((1000, 114))
    im = im.filter(ImageFilter.GaussianBlur(5))
    im.putalpha(im.getchannel("A").point(lambda x: x * 0.27))
    return im


def _streetlight(layer, left, lamp):
    """A moving pool of amber on the paint and a narrower glint in the glass."""
    y, x = np.ogrid[:72, :204]
    dx = (left + x * layer.width / 204 - lamp + 615) % 1230 - 615
    glass = np.exp(-(((y - 19) / 10) ** 2) - ((dx + (y - 17) * 4) / 41) ** 2)
    paint = np.exp(-(((y - 33) / 23) ** 2) - (dx / 211) ** 2)
    light = Image.fromarray(np.uint8(56 * paint + 74 * glass)).resize(layer.size)
    alpha = layer.getchannel("A")
    layer.paste("#FFECB8", (0, 0, *layer.size), light)
    layer.putalpha(alpha)


def taxi(frame, x, road, width, distance, time, speed, lamp):
    """Place the tires on the road. Only the suspension moves vertically."""
    s = width * SCALE / 1000
    left = round(x * SCALE - 510 * s)
    y = round(road * SCALE)

    def paste(im, x0, y0, w, h):
        layer = im.resize((round(w * s), round(h * s)), Image.Resampling.LANCZOS)
        if im is _body():
            _streetlight(layer, left, lamp)
        frame.paste(layer, (x0, y0), layer)

    paste(_reflection(), left, y - round(25 * s), 1020, 125)
    d = ImageDraw.Draw(frame, "RGBA")
    for r, c in [(524, 48), (476, 70), (442, 178)]:
        d.ellipse(
            (x * SCALE - r * s, y - 21 * s, x * SCALE + r * s, y + (r - 300) * s / 13),
            (3, 5, 14, c),
        )
    spring = speed * (0.85 * math.sin(7 * time) + 0.48 * math.sin(16 * time))
    paste(_body(), left, y - round((342 + spring) * s), 1020, 355)
    roll = (distance / RADIUS) % math.tau
    tire = _wheel().rotate(-math.degrees(roll), Image.Resampling.BILINEAR)
    if speed > 0.02:
        # Integrate a short shutter interval to soften spoke aliasing at 24 fps.
        for i, delta in enumerate((-7, 7, -3.5, 3.5), 2):
            exposed = _wheel().rotate(
                -math.degrees(roll) + delta * speed, Image.Resampling.BILINEAR
            )
            tire = Image.blend(tire, exposed, 1 / i)
    for ax in AXLES:
        paste(tire, left + round(s * (ax - RADIUS)), y - round(s * 140), 140, 140)
