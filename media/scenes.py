"""Seven camera sequences. An edit mark is a change in the story, not a slide change."""

from __future__ import annotations

from dataclasses import dataclass

from PIL import Image, ImageDraw, ImageFilter
from result_shots import budget, scale
from study_shots import archive, fleet, routes
from travel_shots import arrival, departure
from visuals import SIZE, clamp, ease


@dataclass(frozen=True)
class Shot:
    name: str
    beat: int
    cue: int = 0


CHAPTERS = (
    (
        Shot("At the curb", 0),
        Shot("Incoming message", 1),
        Shot("The question", 2),
        Shot("Two estimates", 3),
    ),
    (Shot("January archive", 0), Shot("Pickup and destination", 1), Shot("The test week", 2)),
    (
        Shot("Scale and error", 0),
        Shot("First million", 0, 2),
        Shot("Sampling at 100k", 1),
        Shot("Which days?", 2),
        Shot("Paired errors", 2, 1),
        Shot("Sampling versus scale", 3),
        Shot("Back to the cab", 3, 1),
    ),
    (Shot("A directed route", 0), Shot("Rare routes", 1), Shot("Seven days", 2)),
    (Shot("The whole fleet", 0), Shot("Gain per ride", 1), Shot("Contribution to the week", 2)),
    (
        Shot("Five minutes", 0),
        Shot("Crossings from 100k", 0, 1),
        Shot("Crossings from 1M", 1),
        Shot("Batch time", 1, 3),
        Shot("Matched clocks", 2),
        Shot("One fit and one week", 3),
        Shot("Token cost", 4),
    ),
    (
        Shot("Three prior trips", 0),
        Shot("Estimate at pickup", 1),
        Shot("The reply", 2),
        Shot("The decision", 3),
    ),
)
CAMERAS = (departure, archive, scale, routes, fleet, budget, arrival)


def cut_points(chapter, beat_starts, duration, cue_starts=()):
    starts = (0.0, *beat_starts[1:], duration)
    shots = CHAPTERS[chapter]
    if len(beat_starts) != shots[-1].beat + 1:
        raise ValueError("narration and shot list differ")
    marks = []
    for shot in shots:
        start, end = starts[shot.beat : shot.beat + 2]
        phrases = [c for c in cue_starts if start - 1e-6 <= c < end - 1e-6]
        marks.append(phrases[shot.cue] if shot.cue else start)
    if not all(a < b for a, b in zip(marks, (*marks[1:], duration))):
        raise ValueError("invalid shot timings")
    return tuple(marks)


def wipe_mask(progress):
    """Near-field occlusion: a passing post travels in the same direction as the lamps."""
    w, h = SIZE
    edge = round(w + 100 - (w + 200) * clamp(progress))
    mask = Image.new("L", SIZE)
    ImageDraw.Draw(mask).rectangle((edge, 0, max(edge, w), h), 255)
    return mask.filter(ImageFilter.BoxBlur(40))


def render_frame(film, ch, t, following=None):
    frame = CAMERAS[ch.index](film.v, t, ch.cue_starts, ch.duration)
    if not following:
        return frame
    # Only cross the lens when switching between street and aerial views.
    # The incoming camera is already travelling while the post is on screen.
    lead = 0.48
    if ch.index in (0, 2) and t > ch.duration - lead:
        next_t = t - ch.duration
        p = ease((next_t + lead) / lead)
        incoming = CAMERAS[following.index](
            film.v, next_t, following.cue_starts, following.duration
        )
        mask = wipe_mask(p)
        frame = Image.composite(incoming, frame, mask)
        frame.paste("#070F20", (0, 0, *SIZE), mask.point(lambda n: min(255, 4 * min(n, 255 - n))))
    elif ch.index == 5 and t > ch.duration - 0.6:
        next_t = t - ch.duration
        incoming = arrival(film.v, next_t, following.cue_starts, following.duration)
        frame = Image.blend(frame, incoming, ease(1 + next_t / 0.6))
    return frame
