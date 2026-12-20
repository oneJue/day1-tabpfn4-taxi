"""Rebuild the English film from saved predictions and voice takes."""

from __future__ import annotations

import argparse
import json
import math
import os
import re
import shutil
import subprocess
import tempfile
import wave
from bisect import bisect_right
from collections.abc import Sequence
from dataclasses import dataclass
from functools import cache
from pathlib import Path

import numpy as np
from film_data import Film, load_film
from scenes import CHAPTERS, cut_points, render_frame
from visuals import SIZE

ROOT = Path(__file__).resolve().parent
FPS = 24
WIDTH, HEIGHT = SIZE
SAMPLE_RATE = 48_000
CHANNELS = 2
SAMPLES_PER_FRAME = SAMPLE_RATE // FPS
HEAD_SECONDS = 0.25
TAIL_SECONDS = 0.50
END_CARD_HOLD = 1.0


@cache
def ffmpeg() -> str:
    if binary := os.environ.get("FFMPEG") or shutil.which("ffmpeg"):
        return binary
    import imageio_ffmpeg

    return imageio_ffmpeg.get_ffmpeg_exe()


def _run(*args: str | Path) -> bytes:
    return subprocess.run(
        [ffmpeg(), "-v", "error", *map(str, args)], capture_output=True, check=True
    ).stdout


def _decode_audio(path: Path) -> np.ndarray:
    raw = _run(
        "-i",
        path,
        "-map",
        "0:a:0",
        "-ac",
        str(CHANNELS),
        "-ar",
        str(SAMPLE_RATE),
        "-f",
        "f32le",
        "-",
    )
    samples = np.frombuffer(raw, dtype="<f4").reshape(-1, CHANNELS)
    if not samples.size:
        raise ValueError(f"Empty audio: {path}")
    return samples


@dataclass(frozen=True)
class ChapterTiming:
    index: int
    start: float
    frames: int
    sentence_starts: tuple[float, ...]
    sentences: list[str]
    caption_times: tuple[tuple[float, float], ...]

    @property
    def duration(self) -> float:
        return self.frames / FPS

    @property
    def cue_starts(self) -> tuple[float, ...]:
        return tuple(start for start, _ in self.caption_times)


@dataclass(frozen=True)
class FilmTimeline:
    chapters: tuple[ChapterTiming, ...]
    total_frames: int

    @property
    def total_seconds(self) -> float:
        return self.total_frames / FPS


def _load_alignment(
    path: Path,
    script: Sequence[Sequence[str]],
    audio_seconds: Sequence[float],
) -> list:
    """Validate recorded beat and caption spans, then apply the chapter head pad."""
    raw = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(raw, dict) or type(raw.get("version")) is not int or raw["version"] != 2:
        raise ValueError(f"{path}: expected alignment version 2")
    chapters = raw.get("chapters")
    if not isinstance(chapters, list) or len(chapters) != len(script):
        raise ValueError(f"{path}: expected {len(script)} chapters")
    spans = []
    for index, (entry, lines, duration) in enumerate(
        zip(chapters, script, audio_seconds, strict=True), 1
    ):
        source = f"{path}, chapter {index}"
        if not isinstance(entry, dict) or entry.get("text") != list(lines):
            raise ValueError(f"{source}: aligned text does not match the narration")
        starts, ends = entry.get("starts"), entry.get("ends")
        if not all(isinstance(v, list) and len(v) == len(lines) for v in (starts, ends)):
            raise ValueError(f"{source}: expected one start and end per narration beat")
        previous_end = 0.0
        for beat, (start, end) in enumerate(zip(starts, ends), 1):
            if not all(type(v) in (int, float) and math.isfinite(v) for v in (start, end)):
                raise ValueError(f"{source}, beat {beat}: invalid timestamp")
            if not previous_end <= start < end <= duration + 0.001:
                raise ValueError(
                    f"{source}, beat {beat}: overlapping or out-of-range interval {start}–{end}"
                )
            previous_end = end
        marks = entry["cue_times"]
        counts = [len(beat.split("\n\n")) for beat in lines]
        if len(marks) != sum(counts):
            raise ValueError(f"{source}: caption count does not match narration")
        previous, offset = 0.0, 0
        for start, end, count in zip(starts, ends, counts, strict=True):
            group = marks[offset : offset + count]
            if (group[0][0], group[-1][1]) != (start, end):
                raise ValueError(f"{source}: captions do not match the recorded beat")
            for a, b in group:
                if not previous <= a < b <= duration + 0.001:
                    raise ValueError(f"{source}: invalid caption times")
                previous = b
            offset += count
        spans.append(
            (
                tuple(HEAD_SECONDS + v for v in starts),
                tuple((HEAD_SECONDS + a, HEAD_SECONDS + b) for a, b in marks),
            )
        )
    return spans


def _build_timeline(film: Film, audio_dir: Path) -> tuple[FilmTimeline, np.ndarray]:
    speeches = [_decode_audio(audio_dir / f"{i:02d}.flac") for i in range(1, len(film.script) + 1)]
    spans = _load_alignment(
        audio_dir / "alignment.json",
        film.script,
        [len(s) / SAMPLE_RATE for s in speeches],
    )
    head = round(HEAD_SECONDS * SAMPLE_RATE)
    chapters, tracks = [], []
    current = 0
    for i, (speech, sentences, (starts, captions)) in enumerate(
        zip(speeches, film.script, spans, strict=True)
    ):
        tail = TAIL_SECONDS + (END_CARD_HOLD if i == len(speeches) - 1 else 0)
        frames = math.ceil((head + len(speech) + round(tail * SAMPLE_RATE)) / SAMPLES_PER_FRAME)
        tracks.append(
            np.pad(
                speech,
                ((head, frames * SAMPLES_PER_FRAME - head - len(speech)), (0, 0)),
            )
        )
        chapters.append(ChapterTiming(i, current / FPS, frames, starts, sentences, captions))
        current += frames
    return FilmTimeline(tuple(chapters), current), np.concatenate(tracks)


def _normalise_peak(waveform: np.ndarray, peak: float = 1.0) -> np.ndarray:
    current = float(np.max(np.abs(waveform))) if waveform.size else 0.0
    if current <= 1e-12:
        return waveform
    return waveform * (peak / current)


def _street_pass(seconds: float, seed: int) -> np.ndarray:
    """Low tire hiss as a cab crosses the camera. Synthesized, not a sampled recording."""
    rng = np.random.default_rng(seed)
    n = round(seconds * SAMPLE_RATE)
    t = np.arange(n) / SAMPLE_RATE
    env = np.sin(np.pi * t / seconds) ** 2
    noise = np.convolve(rng.normal(0.0, 1.0, n), np.ones(40) / 40, mode="same")
    rumble = np.sin(2 * np.pi * (84 * t - 2.2 * t * t))
    return _normalise_peak(((noise + 0.16 * rumble) * env).astype(np.float32))


def _add_stereo_event(
    track: np.ndarray,
    start_sample: int,
    waveform: np.ndarray,
    gain: float,
    *,
    left: float = 1.0,
    right: float = 1.0,
) -> None:
    if start_sample < 0 or start_sample >= len(track):
        return
    end = min(len(track), start_sample + len(waveform))
    length = end - start_sample
    if length <= 0:
        return
    track[start_sample:end, 0] += waveform[:length] * gain * left
    track[start_sample:end, 1] += waveform[:length] * gain * right


def _build_sfx(timeline: FilmTimeline) -> np.ndarray:
    """Make sparse, original cue hits; narration remains the foreground."""
    total_samples = timeline.total_frames * SAMPLES_PER_FRAME
    sfx = np.zeros((total_samples, CHANNELS), dtype=np.float32)
    # Let traffic pan across the opening and the final hold.
    for chapter_number, length in ((0, 2.8), (-1, 3.1)):
        chapter = timeline.chapters[chapter_number]
        start = chapter.start if chapter_number == 0 else chapter.start + chapter.duration - length
        event = _street_pass(length, 812 + chapter_number)
        pan = np.linspace(0.9, 0.35, len(event))
        _add_stereo_event(sfx, round(start * SAMPLE_RATE), event * pan, 0.019, right=0.0)
        _add_stereo_event(sfx, round(start * SAMPLE_RATE), event * pan[::-1], 0.019, left=0.0)
    # Let the street arrive just before the cut back to the passenger. The phone
    # chime also anticipates its insert; neither interrupts a numerical comparison.
    street = _street_pass(4.1, 428)
    _add_stereo_event(
        sfx,
        round((timeline.chapters[-1].start - 0.36) * SAMPLE_RATE),
        street,
        0.015,
        left=0.68,
    )
    # The traffic continues under the message and fades as we move overhead.
    for ch, offset, length in (
        (0, 1.5, 16.8),
        (-1, 1.4, 11.6),
        (2, timeline.chapters[2].cue_starts[-1] - 0.28, 3.4),
    ):
        _add_stereo_event(
            sfx,
            round((timeline.chapters[ch].start + offset) * SAMPLE_RATE),
            _street_pass(length, 739 + ch),
            0.012,
            right=0.75,
        )
    time = np.arange(round(0.31 * SAMPLE_RATE)) / SAMPLE_RATE
    chime = np.sin(np.pi * time / 0.31) ** 2 * (
        np.sin(2 * np.pi * 698 * time) + 0.3 * np.sin(2 * np.pi * 1047 * time)
    )
    _add_stereo_event(
        sfx,
        round((timeline.chapters[0].sentence_starts[1] - 0.16) * SAMPLE_RATE),
        chime,
        0.025,
        right=0.72,
    )
    return sfx


def _write_wav(path: Path, samples: np.ndarray) -> None:
    if samples.ndim != 2 or samples.shape[1] != CHANNELS:
        raise ValueError("soundtrack must be stereo")
    clipped = np.clip(samples, -1.0, 1.0)
    pcm = np.round(clipped * 32767.0).astype("<i2")
    with wave.open(str(path), "wb") as handle:
        handle.setnchannels(CHANNELS)
        handle.setsampwidth(2)
        handle.setframerate(SAMPLE_RATE)
        handle.writeframes(pcm.tobytes())


@dataclass(frozen=True)
class Cue:
    start: float
    end: float
    text: str


def _build_cues(timeline: FilmTimeline, script: Sequence[Sequence[str]]) -> list[Cue]:
    """Both languages follow the phrases of the single English soundtrack."""
    cues = []
    for chapter, beats in zip(timeline.chapters, script, strict=True):
        texts = []
        for original, beat in zip(chapter.sentences, beats, strict=True):
            if original.count("\n\n") != beat.count("\n\n"):
                raise ValueError(f"Mismatched caption breaks in chapter {chapter.index + 1}")
            texts.extend(beat.split("\n\n"))
        for text, (start, end) in zip(texts, chapter.caption_times, strict=True):
            cues.append(Cue(chapter.start + start, chapter.start + end, text))
    return cues


ZH_CHAPTERS = (
    "同一趟车，两个预测",
    "用下一周的行程检验预测",
    "增加数据，还是换一种抽样方法？",
    "少见路线的误差降幅最大",
    "从每趟改善到全周贡献",
    "五分钟能否达标？整批预测要多久？",
    "这一趟的答案，以及这一周的结论",
)


def _reading_copy(timeline, translations):
    sections = [
        "# 纽约出租车行程预测：多少历史数据才有用？",
        "英文旁白的中文译稿。时间标记对应各章开场。",
    ]
    for ch, title, beats in zip(timeline.chapters, ZH_CHAPTERS, translations, strict=True):
        minute, second = divmod(round(ch.start), 60)
        sections.append(f"## {minute}:{second:02}　{title}")
        sections.extend(re.sub(r"\s*\n\s*", "", beat) for beat in beats)
    return "\n\n".join(sections) + "\n"


def _srt_stamp(seconds: float) -> str:
    milliseconds = max(0, round(seconds * 1000))
    sec, milliseconds = divmod(milliseconds, 1000)
    minutes, sec = divmod(sec, 60)
    hours, minutes = divmod(minutes, 60)
    return f"{hours:02d}:{minutes:02d}:{sec:02d},{milliseconds:03d}"


def _validate_cues(cues: Sequence[Cue], total_seconds: float, *, chinese=False) -> None:
    if not cues:
        raise RuntimeError("no subtitle cues were generated")
    previous_end = -1.0
    for index, cue in enumerate(cues, start=1):
        if not (0.0 <= cue.start < cue.end <= total_seconds + 1e-6):
            raise RuntimeError(
                f"invalid subtitle timing at cue {index}: {cue.start:.3f}-{cue.end:.3f}s"
            )
        if cue.start < previous_end - 1e-6:
            raise RuntimeError(
                f"subtitle cues overlap or are out of order at cue {index}: "
                f"start={cue.start:.3f}s, previous_end={previous_end:.3f}s"
            )
        previous_end = cue.end
        lines = cue.text.splitlines()
        if not 1 <= len(lines) <= 2 or any(not line.strip() or len(line) > 48 for line in lines):
            raise RuntimeError(f"invalid subtitle line length at cue {index}")
        if chinese:
            if any(len(line) > 34 for line in lines):
                raise RuntimeError(f"Chinese subtitle is too wide at cue {index}")
            continue
        words = cue.text.split()
        if len(words) < 2 and len(lines) > 1:
            raise RuntimeError(f"orphan-word subtitle at cue {index}: {cue.text!r}")
        if len(words) >= 4 and any(len(line.split()) < 2 for line in lines):
            raise RuntimeError(f"orphan-word line at cue {index}: {cue.text!r}")


def _write_srt(path: Path, cues: Sequence[Cue]) -> None:
    blocks = [
        f"{index}\n{_srt_stamp(cue.start)} --> {_srt_stamp(cue.end)}\n{cue.text}"
        for index, cue in enumerate(cues, start=1)
    ]
    path.write_text("\n\n".join(blocks) + "\n", encoding="utf-8")


def _write_mix(path: Path, voice: np.ndarray, effects: np.ndarray) -> None:
    mix = voice + effects
    peak = float(np.max(np.abs(mix)))
    if peak > 0.96:
        mix *= 0.96 / peak
    _write_wav(path, mix)


def _encode(
    film: Film,
    timeline: FilmTimeline,
    audio: Path,
    captions: Path,
    output: Path,
) -> None:
    args = [
        ffmpeg(),
        "-v",
        "error",
        "-nostdin",
        "-f",
        "rawvideo",
        "-pix_fmt",
        "rgb24",
        "-video_size",
        f"{WIDTH}x{HEIGHT}",
        "-framerate",
        str(FPS),
        "-i",
        "pipe:0",
    ]
    args += [
        "-i",
        str(audio),
        "-i",
        str(captions),
        "-map",
        "0:v:0",
        "-map",
        "1:a:0",
        "-map",
        "2:s:0",
        "-c:v",
        "libx264",
        "-preset",
        "medium",
        "-crf",
        "19",
        "-profile:v",
        "high",
        "-level",
        "4.1",
        "-pix_fmt",
        "yuv420p",
        "-g",
        str(2 * FPS),
        "-c:a",
        "aac",
        "-b:a",
        "128k",
        "-c:s",
        "mov_text",
        "-map_metadata",
        "-1",
        "-movflags",
        "+faststart",
    ]
    # Do not let player language preferences select another dub.
    for stream in ("a:0", "s:0"):
        args += [
            f"-metadata:s:{stream}",
            "language=eng",
            f"-metadata:s:{stream}",
            "handler_name=English",
            f"-disposition:{stream}",
            "default" if stream == "a:0" else "0",
        ]
    with (
        tempfile.TemporaryFile() as errors,
        subprocess.Popen([*args, str(output)], stdin=subprocess.PIPE, stderr=errors) as process,
    ):
        starts = [ch.start for ch in timeline.chapters]
        try:
            with process.stdin as pipe:
                for index in range(timeline.total_frames):
                    time = index / FPS
                    ch = timeline.chapters[bisect_right(starts, time) - 1]
                    following = (
                        timeline.chapters[ch.index + 1] if ch.index + 1 < len(starts) else None
                    )
                    frame = render_frame(film, ch, time - ch.start, following)
                    pipe.write(frame.tobytes())
        except BrokenPipeError:
            pass  # The encoder's diagnostics are more useful than the pipe error.
        except BaseException:
            process.kill()
            raise
        if process.wait():
            errors.seek(0)
            raise RuntimeError(errors.read().decode("utf-8", "replace").strip())


def _verify_final(video: Path, timeline: FilmTimeline, captions: Path, english: np.ndarray) -> None:
    """Verify the actual AAC signal against the English takes, not just its label."""
    progress = _run(
        "-xerror",
        "-progress",
        "pipe:1",
        "-i",
        video,
        "-map",
        "0:v:0",
        "-f",
        "null",
        "-",
    ).decode()
    frames = re.findall(r"^frame=([0-9]+)", progress, re.MULTILINE)
    if not frames or int(frames[-1]) != timeline.total_frames:
        raise ValueError("Encoded frame count differs from the edit")
    headers = _run("-i", video, "-map", "0:a", "-c", "copy", "-t", "0", "-f", "framehash", "-")
    if headers.count(b"#media_type") != 1:
        raise ValueError("Expected exactly one audio stream")
    pcm = _run(
        "-xerror",
        "-i",
        video,
        "-map",
        "0:a:m:language:eng",
        "-ar",
        SAMPLE_RATE,
        "-ac",
        CHANNELS,
        "-f",
        "f32le",
        "-",
    )
    audio = np.frombuffer(pcm, "<f4").reshape(-1, CHANNELS)
    if abs(len(audio) - len(english)) > SAMPLE_RATE * 0.05 or not 0.03 < np.max(np.abs(audio)) < 1:
        raise ValueError("Bad decoded audio duration or level")
    for chapter in timeline.chapters:
        start = round(chapter.start * SAMPLE_RATE)
        end = min(len(audio), start + chapter.frames * SAMPLES_PER_FRAME)
        if not np.corrcoef(audio[start:end, 0], english[start:end, 0])[0, 1] > 0.98:
            raise ValueError(f"Chapter {chapter.index + 1} differs from the English take")
    embedded = _run("-i", video, "-map", "0:s:m:language:eng", "-f", "srt", "-")
    if embedded.decode().strip() != captions.read_text(encoding="utf-8").strip():
        raise ValueError("Embedded captions differ from the English SRT")


def _edit_timing(timeline: FilmTimeline) -> dict:
    shots = []
    for ch in timeline.chapters:
        marks = cut_points(ch.index, ch.sentence_starts, ch.duration, ch.cue_starts)
        shots.extend(
            {
                "name": shot.name,
                "start": round(ch.start + a, 6),
                "end": round(ch.start + b, 6),
            }
            for shot, a, b in zip(CHAPTERS[ch.index], marks, (*marks[1:], ch.duration), strict=True)
        )
    return {
        "fps": FPS,
        "duration": round(timeline.total_seconds, 6),
        "total_frames": timeline.total_frames,
        "chapters": [
            {
                "index": ch.index,
                "start": round(ch.start, 6),
                "duration": round(ch.duration, 6),
                "cue_starts": [round(t, 6) for t in ch.cue_starts],
            }
            for ch in timeline.chapters
        ],
        "shots": shots,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--audio-dir", type=Path, default=ROOT / "voiceover")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument(
        "--output",
        type=Path,
        default=ROOT / "day1.mp4",
        help="MP4 and matching sidecars",
    )
    mode.add_argument(
        "--edit-timing",
        type=Path,
        help="export shot and English cue times without rendering",
    )
    args = parser.parse_args()

    film = load_film()
    timeline, english = _build_timeline(film, args.audio_dir)
    if args.edit_timing:
        args.edit_timing.write_text(json.dumps(_edit_timing(timeline), indent=2) + "\n")
        return
    if not 165 <= timeline.total_seconds <= 175:
        raise ValueError(f"Film runs {timeline.total_seconds:.2f}s; expected 165–175s")

    translations = json.loads((ROOT / "narration.zh.json").read_text(encoding="utf-8"))
    en = _build_cues(timeline, film.script)
    zh = _build_cues(timeline, translations)
    _validate_cues(en, timeline.total_seconds)
    _validate_cues(zh, timeline.total_seconds, chinese=True)
    output = args.output
    if output.suffix != ".mp4":
        parser.error("--output must end in .mp4")
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=output.parent, prefix=".film-") as folder:
        candidate = Path(folder) / output.name
        subtitles = candidate.with_suffix(".srt"), candidate.with_suffix(".zh.srt")
        _write_srt(subtitles[0], en)
        _write_srt(subtitles[1], zh)
        mix = candidate.with_suffix(".wav")
        _write_mix(mix, english, _build_sfx(timeline))
        _encode(film, timeline, mix, subtitles[0], candidate)
        _verify_final(candidate, timeline, subtitles[0], english)
        if output.resolve() == (ROOT / "day1.mp4").resolve():
            # Sample a title frame between passing street lamps.
            first = timeline.chapters[0]
            cover = render_frame(film, first, first.sentence_starts[2] + 1.0)
            cover.save(candidate.parent / "poster.jpg", quality=94, subsampling=0)
            (candidate.parent / "poster.jpg").replace(ROOT / "poster.jpg")
        reading = candidate.with_suffix(".zh.md")
        reading.write_text(_reading_copy(timeline, translations), encoding="utf-8")
        for path in (*subtitles, reading, candidate):
            path.replace(output.parent / path.name)
    print(
        f"Wrote {output}: {timeline.total_seconds:.3f}s, {timeline.total_frames} frames, English audio and captions, two SRTs."
    )


if __name__ == "__main__":
    try:
        main()
    except subprocess.CalledProcessError as exc:
        raise SystemExit(exc.stderr.decode("utf-8", "replace").strip()) from None
    except (ValueError, RuntimeError, OSError) as exc:
        raise SystemExit(f"error: {exc}") from None
