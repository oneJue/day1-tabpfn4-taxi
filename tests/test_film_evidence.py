"""Check the film’s evidence, edit and caption timings."""

import json
import sys
import unittest
from pathlib import Path
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
with patch.object(sys, "path", [str(ROOT / "media"), *sys.path]):
    import film_data
    import scenes


class FilmFindingsTests(unittest.TestCase):
    def test_five_minute_share_and_rmse_have_the_same_baseline(self):
        v = film_data.load_evidence()
        reduction = 1 - v.runs["v4_full"].rmse / v.runs["v4_100k"].rmse
        self.assertEqual(f"{reduction:.1%}", "4.6%")
        first, last = v.at_1m_vs_100k.net_5m, v.full_vs_1m.net_5m
        self.assertEqual((first, last), (195, 15))
        self.assertEqual(first + last, v.full_vs_100k.net_5m)
        self.assertEqual(f"{first / v.full_vs_100k.net_5m:.0%}", "93%")

    def test_opening_ride_crosses_the_five_minute_boundary(self):
        ride = film_data.load_evidence().ride_example
        self.assertGreater(abs(ride.sample_min - ride.actual_min), 5)
        self.assertLessEqual(abs(ride.estimated_min - ride.actual_min), 5)


class FilmBenchmarkTests(unittest.TestCase):
    def setUp(self):
        self.summary = json.loads(film_data.SUMMARY_PATH.read_text())
        self.runs = {run["id"]: run for run in self.summary["runs"]}

    def test_equal_size_different_trips_is_not_a_match(self):
        self.runs["v35_1m"]["train_row_ids_sha256"] = "different sample"
        with self.assertRaises(ValueError):
            film_data._validate_benchmark(self.summary, self.runs)

    def test_same_wrong_size_is_not_a_million(self):
        for key in ("v4_1m", "v35_1m"):
            self.runs[key]["train_rows"] = 100_000
        with self.assertRaises(ValueError):
            film_data._validate_benchmark(self.summary, self.runs)

    def test_match_uses_the_held_out_week(self):
        for key in ("v4_1m", "v35_1m"):
            self.runs[key]["test_row_ids_sha256"] = "another week"
        with self.assertRaises(ValueError):
            film_data._validate_benchmark(self.summary, self.runs)


class FilmTransitionTests(unittest.TestCase):
    def test_edited_shots_follow_recorded_beats(self):
        takes = json.loads((ROOT / "media/voiceover/alignment.json").read_text())[
            "chapters"
        ]
        for chapter, take in enumerate(takes):
            beats = [0.25 + value for value in take["starts"]]
            end = 0.75 + take["ends"][-1]
            cuts = scenes.cut_points(
                chapter, beats, end, tuple(0.25 + a for a, _ in take["cue_times"])
            )
            self.assertEqual(len(cuts), len(scenes.CHAPTERS[chapter]))
            self.assertEqual(cuts[0], 0.0)
            self.assertTrue(set(beats[1:]).issubset(cuts))
            self.assertTrue(
                set(cuts[1:]).issubset(0.25 + a for a, _ in take["cue_times"])
            )
            self.assertTrue(all(b - a >= 0.75 for a, b in zip(cuts, [*cuts[1:], end])))

    def test_directional_wipe_is_complete(self):
        amounts = []
        for progress in (0.0, 0.5, 1.0):
            mask = scenes.wipe_mask(progress)
            # Include partial coverage from the soft foreground edge.
            coverage = sum(alpha * n for alpha, n in enumerate(mask.histogram()))
            amounts.append(coverage / (255 * mask.width * mask.height))
            if progress == 0.5:
                self.assertEqual(mask.getpixel((0, 0)), 0)
                self.assertEqual(mask.getpixel((mask.width - 1, 0)), 255)
                self.assertAlmostEqual(
                    mask.getpixel((mask.width // 2, 0)), 128, delta=3
                )
        self.assertEqual(amounts[0], 0.0)
        self.assertAlmostEqual(amounts[1], 0.5, places=2)
        self.assertEqual(amounts[2], 1.0)


class CaptionTests(unittest.TestCase):
    @staticmethod
    def _seconds(stamp):
        hours, minutes, seconds = stamp.replace(",", ".").split(":")
        return int(hours) * 3600 + int(minutes) * 60 + float(seconds)

    @classmethod
    def _cues(cls, path):
        for block in path.read_text().strip().split("\n\n"):
            _, times, words = block.split("\n", 2)
            yield *map(cls._seconds, times.split(" --> ")), words

    def test_both_subtitles_follow_the_english_recording(self):
        media = ROOT / "media"
        en = self._cues(media / "day1.srt")
        zh = self._cues(media / "day1.zh.srt")
        takes = json.loads((media / "voiceover/alignment.json").read_text())["chapters"]
        translations = json.loads((media / "narration.zh.json").read_text())
        for take, translation in zip(takes, translations, strict=True):
            marks = iter(take["cue_times"])
            offset = None
            for source, target in zip(take["text"], translation, strict=True):
                for phrase, subtitle in zip(
                    source.split("\n\n"), target.split("\n\n"), strict=True
                ):
                    start, end, text = next(en)
                    self.assertEqual(text, phrase)
                    self.assertEqual(next(zh), (start, end, subtitle))
                    a, b = next(marks)
                    if offset is None:
                        offset = start - a
                    self.assertAlmostEqual(start, offset + a, delta=0.0011)
                    self.assertAlmostEqual(end, offset + b, delta=0.0011)
            self.assertIsNone(next(marks, None))
        self.assertIsNone(next(en, None))
        self.assertIsNone(next(zh, None))
