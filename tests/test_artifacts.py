"""Six-run verification, immutable hashes, and final artifact checks."""

from __future__ import annotations

import hashlib
import json
import unittest
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image

from cases.taxi.data import RUN_IDS, SOURCE_SHA256
from cases.taxi.report import verify_output

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "cases" / "taxi" / "results"
PREDICTIONS_SHA256 = "be351c70698b01d715a650a171d50d20d8caa4d103bed48878a75921a2c9506d"
SUMMARY_SHA256 = "66c82062e29b7ed9b9b2ff1248d8a3330a78f374d150a2e2cd9d8c914b7724c9"


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


class ArtifactTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.summary = json.loads((RESULTS / "summary.json").read_text())
        cls.predictions = pd.read_csv(RESULTS / "predictions.csv.gz")

    def test_existing_verifier_accepts_six_runs_hashes_and_scores(self) -> None:
        verify_output(RESULTS)
        runs = self.summary["runs"]
        self.assertEqual([run["id"] for run in runs], RUN_IDS)
        self.assertEqual(len({run["id"] for run in runs}), 6)
        self.assertEqual(self.summary["raw_sha256"], SOURCE_SHA256)
        self.assertEqual(len(self.predictions), 28000)
        self.assertEqual(self.predictions.day.nunique(), 7)
        self.assertTrue((self.predictions.groupby("day").size() == 4000).all())
        self.assertEqual(
            set(self.predictions.columns),
            {
                "row_id",
                "day",
                "actual_min",
                "pickup_zone",
                "dropoff_zone",
                "train_route_count",
                *RUN_IDS,
            },
        )

    def test_immutable_source_artifacts_are_unchanged(self) -> None:
        self.assertEqual(sha256(RESULTS / "predictions.csv.gz"), PREDICTIONS_SHA256)
        self.assertEqual(sha256(RESULTS / "summary.json"), SUMMARY_SHA256)

    def test_only_requested_derived_deliverables_are_present(self) -> None:
        expected = {
            "predictions.csv.gz",
            "summary.json",
            "paired_four_groups.csv",
            "day_band_pairs.csv",
            "exact_crossings.csv",
            "figures/route_gains.png",
        }
        actual = {
            str(path.relative_to(RESULTS))
            for path in RESULTS.rglob("*")
            if path.is_file()
        }
        self.assertEqual(actual, expected)

    def test_route_gains_figure_is_substantive(self) -> None:
        path = RESULTS / "figures" / "route_gains.png"
        with Image.open(path) as image:
            self.assertEqual(image.format, "PNG")
            self.assertGreaterEqual(image.width, 2400)
            self.assertGreaterEqual(image.height, 900)
            pixels = np.asarray(image.convert("RGB"))
        self.assertGreater(float(pixels.std()), 20.0)
        self.assertGreater(path.stat().st_size, 100_000)

    def test_group_table_labels_all_counts_and_weighted_total(self) -> None:
        groups = pd.read_csv(RESULTS / "paired_four_groups.csv")
        self.assertEqual(groups.n_paired.tolist(), [84, 507, 1469, 25940])
        self.assertAlmostEqual(float(groups.weighted_contribution_seconds.sum()), 6.6369879804814635, places=10)


if __name__ == "__main__":
    unittest.main()
