# /// script
# requires-python = ">=3.12,<3.13"
# dependencies = [
#   "kokoro==0.9.4", "misaki[en]==0.9.4", "transformers==4.57.6", "torch==2.15.0",
#   "en-core-web-sm @ https://github.com/explosion/spacy-models/releases/download/en_core_web_sm-3.8.0/en_core_web_sm-3.8.0-py3-none-any.whl",
#   "matplotlib==3.11.2", "pillow==13.0.0", "num2words==0.5.14",
#   "soundfile==0.14.0", "pyloudnorm==0.2.0", "imageio-ffmpeg==0.8.2",
# ]
# ///
"""Optional voice session. Normal film builds use the checked-in FLAC masters."""

import argparse
import json
import re
import subprocess
from pathlib import Path
from tempfile import TemporaryDirectory

import imageio_ffmpeg
import numpy as np
import pyloudnorm as pyln
import soundfile as sf
import torch
from huggingface_hub import hf_hub_download
from kokoro import KModel, KPipeline
from num2words import num2words

ROOT = Path(__file__).resolve().parent
MODEL = "hexgrad/Kokoro-82M"
REVISION = "f3ff3571791e39611d31c381e3a41a3af07b4987"
VOICE = "af_heart"
RATE = 24000
# A chapter can exceed Kokoro's single-take token limit. Long scenes are voiced
# in sentence-safe chunks with only a short, natural pause between takes.
CHUNK_CHARS = 360
CHUNK_GAP_SECONDS = 0.16
# Let the numerical comparisons breathe without slowing the passenger dialogue.
PACE = (1.04, 1.06, 1.045, 1.03, 1.01, 1.045, 1.02)


def spoken(text):
    """Read numbers as American English, but keep digits in the captions."""

    def number(match):
        raw = match[0]
        if "." in raw:
            whole, fraction = raw.split(".", 1)
            digits = " ".join(num2words(int(digit)) for digit in fraction)
            return f"{num2words(int(whole))} point {digits}"
        return num2words(int(raw.replace(",", ""))).replace(" and ", " ")

    return re.sub(
        r"\b\d+(?:,\d{3})*(?:\.\d+)?\b",
        number,
        text.replace("TabPFN-4", "Tab P F N four").replace("TabPFN", "Tab P F N"),
    )


def session(model_dir=None, voice=VOICE):
    def asset(name):
        return (
            str(model_dir / name)
            if model_dir
            else hf_hub_download(repo_id=MODEL, filename=name, revision=REVISION)
        )

    torch.set_num_threads(4)
    model = KModel(
        repo_id=MODEL, config=asset("config.json"), model=asset("kokoro-v1_0.pth")
    ).eval()
    return KPipeline("a", repo_id=MODEL, model=model), asset(f"voices/{voice}.pt")


def _take(pipeline, voice, paragraph, speed):
    results = list(pipeline(paragraph, voice=voice, speed=speed, split_pattern=None))
    if len(results) != 1:
        raise ValueError("Voice chunk exceeds the single-take limit; shorten it.")
    take = results[0]
    audio = np.asarray(take.audio, dtype=np.float32).reshape(-1)
    if "".join(t.text + t.whitespace for t in take.tokens).strip() != paragraph:
        raise ValueError("Tokenizer changed the script; alignment needs review.")
    words = []
    pos = 0
    for token in take.tokens:
        if any(c.isalnum() for c in token.text):
            if not token.phonemes or token.start_ts is None or token.end_ts is None:
                raise ValueError(f"Unvoiced or unaligned word: {token.text}")
            words.append((pos, token.start_ts, token.end_ts))
        pos += len(token.text + token.whitespace)
    return audio, words


def _chunks(phrases):
    """Pack whole beats into takes under the model's token limit."""
    chunks, current, size = [], [], 0
    for beat in phrases:
        text = " ".join(beat)
        added = len(text) + (1 if current else 0)
        if current and size + added > CHUNK_CHARS:
            chunks.append(current)
            current, size = [], 0
            added = len(text)
        current.append(beat)
        size += added
    if current:
        chunks.append(current)
    return chunks


def record(pipeline, voice, captions, speed):
    phrases = [
        [spoken(" ".join(cue.split())) for cue in beat.split("\n\n")]
        for beat in captions
    ]
    chunks = _chunks(phrases)
    takes, beat_marks = [], []
    offset = 0.0
    for chunk_index, chunk in enumerate(chunks):
        paragraph = " ".join(phrase for beat in chunk for phrase in beat)
        # The model sees a complete run of beats, but never an overlong chapter.
        audio, words = _take(pipeline, voice, paragraph, speed)
        pos = 0
        for beat in chunk:
            marks = []
            for phrase in beat:
                region = [w for w in words if pos <= w[0] < pos + len(phrase)]
                if not region:
                    raise ValueError(f"Could not align phrase: {phrase!r}")
                marks.append([offset + region[0][1], offset + region[-1][2]])
                pos += len(phrase) + 1
            beat_marks.append(marks)
        takes.append(audio)
        offset += len(audio) / RATE
        if chunk_index + 1 < len(chunks):
            takes.append(np.zeros(round(CHUNK_GAP_SECONDS * RATE), dtype=np.float32))
            offset += CHUNK_GAP_SECONDS
    audio = np.concatenate(takes)
    starts = [marks[0][0] for marks in beat_marks]
    ends = [marks[-1][1] for marks in beat_marks]
    cue_times = [mark for marks in beat_marks for mark in marks]
    if not all(0 <= a < b <= len(audio) / RATE for a, b in cue_times):
        raise ValueError("Bad model timings")
    return audio, {
        "text": list(captions),
        "starts": starts,
        "ends": ends,
        "cue_times": cue_times,
    }


def master(samples, gain):
    # Oversampled look-ahead catches isolated consonant peaks; compensation keeps
    # the performance at the original sample positions, including the first word.
    ff = imageio_ffmpeg.get_ffmpeg_exe()
    filters = (
        f"volume={gain:.9f},aresample=96000,"
        "alimiter=limit=0.81:attack=5:release=65:level=0:latency=1,"
        f"aresample={RATE}"
    )
    result = subprocess.run(
        [
            ff,
            "-v",
            "error",
            "-f",
            "f32le",
            "-ar",
            str(RATE),
            "-ac",
            "1",
            "-i",
            "pipe:0",
            "-af",
            filters,
            "-f",
            "f32le",
            "pipe:1",
        ],
        input=np.asarray(samples, dtype="<f4").tobytes(),
        stdout=subprocess.PIPE,
        check=True,
    )
    out = np.frombuffer(result.stdout, dtype="<f4")
    if len(out) != len(samples):
        raise RuntimeError(
            f"Mastering changed take length: {len(samples)} -> {len(out)}"
        )
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--model-dir",
        type=Path,
        help="optional pre-downloaded pinned Kokoro model tree",
    )
    parser.add_argument("--output", type=Path, default=ROOT / "voiceover")
    args = parser.parse_args()
    pipeline, voice = session(args.model_dir)
    tracks, chapters = [], []
    for i, (captions, pace) in enumerate(
        zip(json.loads((ROOT / "narration.json").read_text()), PACE, strict=True), 1
    ):
        torch.manual_seed(1600 + i)
        samples, marks = record(pipeline, voice, captions, pace)
        print(f"Take {i:02}: {len(samples) / RATE:.2f} s", flush=True)
        tracks.append(np.pad(samples, (0, round((1.35 if i == 7 else 0.60) * RATE))))
        chapters.append(marks)
    # Keep the relative dynamics across scenes. No per-line normalization.
    meter = pyln.Meter(RATE)
    gain = 10 ** ((-17 - meter.integrated_loudness(np.concatenate(tracks))) / 20)
    tracks = [master(t, gain) for t in tracks]
    print(
        f"Master: {meter.integrated_loudness(np.concatenate(tracks)):.1f} LUFS (mono)"
    )
    args.output.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=args.output) as tmp:
        stage = Path(tmp)
        for i, samples in enumerate(tracks, 1):
            sf.write(stage / f"{i:02}.flac", samples, RATE, subtype="PCM_16")
        (stage / "alignment.json").write_text(
            json.dumps(
                {
                    "version": 2,
                    "model": MODEL,
                    "revision": REVISION,
                    "voice": VOICE,
                    "chapters": chapters,
                },
                indent=2,
            )
            + "\n"
        )
        for src in sorted(stage.iterdir()):
            src.replace(args.output / src.name)


if __name__ == "__main__":
    main()
