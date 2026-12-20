"""Paired-group, day × band, and exact-crossing conservation tests."""

from __future__ import annotations

import math
import unittest
from pathlib import Path

import pandas as pd

from cases.taxi.report import verify_output
from cases.taxi.slices import (
    BANDS,
    PAIRS,
    PRIMARY,
    day_band_table,
    exact_crossings,
    four_groups,
    overall_pair,
    paired_errors,
    print_findings,
)

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "cases" / "taxi" / "results"


class SliceTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.summary, predictions = verify_output(RESULTS)
        cls.frame, cls.errors = paired_errors(predictions)
        cls.overall = overall_pair(cls.frame, cls.errors)
        cls.groups = four_groups(cls.frame, cls.errors, cls.overall)
        cls.day_band = day_band_table(cls.frame, cls.errors, cls.overall)
        cls.crossings = exact_crossings(cls.frame, cls.errors)

    def test_report_rejects_different_million_trip_samples(self) -> None:
        runs = [dict(run) for run in self.summary["runs"]]
        previous = next(r for r in runs if r["id"] == "v35_1m")
        previous["train_row_ids_sha256"] = "different trip IDs"
        with self.assertRaisesRegex(ValueError, "Unmatched"):
            print_findings(
                {**self.summary, "runs": runs},
                self.overall,
                self.groups,
                self.crossings,
            )

    def test_four_groups_conserve_and_include_signed_gain(self) -> None:
        self.assertEqual(self.groups.band.tolist(), BANDS)
        self.assertEqual(int(self.groups.n_paired.sum()), int(self.overall["n_paired"]))
        self.assertAlmostEqual(float(self.groups.weight.sum()), 1.0, places=14)
        rare = self.groups.set_index("band").loc["1–9"]
        self.assertEqual(f"{rare.weight:.1%}", "1.8%")
        self.assertEqual(f"{rare.share_of_overall_gain:.0%}", "34%")
        self.assertAlmostEqual(
            float(self.groups.weighted_contribution_seconds.sum()),
            float(self.overall["mae_gain_seconds"]),
            places=10,
        )
        self.assertAlmostEqual(
            float(self.groups.share_of_overall_gain.sum()), 1.0, places=12
        )
        self.assertEqual(int(self.groups.better.sum()), int(self.overall["better"]))
        self.assertEqual(int(self.groups.worse.sum()), int(self.overall["worse"]))
        self.assertTrue((self.groups.mae_gain_seconds > 0).all())
        for _, row in self.groups.iterrows():
            self.assertEqual(int(row.better + row.tied + row.worse), int(row.n_paired))
            for threshold in (1, 5):
                self.assertEqual(
                    int(row[f"net_within_{threshold}m"]),
                    int(row[f"entered_within_{threshold}m"])
                    - int(row[f"left_within_{threshold}m"]),
                )

    def test_all_day_band_cells_and_signed_gain(self) -> None:
        self.assertEqual(len(self.day_band), 28)
        self.assertEqual(self.day_band.day.nunique(), 7)
        self.assertEqual(set(self.day_band.band), set(BANDS))
        self.assertFalse(self.day_band.duplicated(["day", "band"]).any())
        self.assertEqual(
            int(self.day_band.n_paired.sum()), int(self.overall["n_paired"])
        )
        self.assertAlmostEqual(
            float(self.day_band.weighted_contribution_seconds.sum()),
            float(self.overall["mae_gain_seconds"]),
            places=10,
        )
        self.assertTrue((self.day_band.mae_gain_min < 0).any())

    def test_empty_day_band_cells_are_preserved(self) -> None:
        index = [1, 2, 3]
        frame = pd.DataFrame(
            {
                "day": ["2025-01-01", "2025-01-01", "2025-01-02"],
                "band": pd.Categorical(
                    ["0", "1–9", "100+"], categories=BANDS, ordered=True
                ),
                "pickup_zone": ["1", "2", "3"],
                "dropoff_zone": ["4", "5", "6"],
            },
            index=index,
        )
        errors = pd.DataFrame(
            {PRIMARY[0]: [1.0, 4.0, 2.0], PRIMARY[1]: [2.0, 1.0, 2.0]}, index=index
        )
        table = day_band_table(frame, errors, overall_pair(frame, errors))
        self.assertEqual(len(table), 2 * len(BANDS))
        self.assertEqual(int(table.is_empty.sum()), 5)
        empty = table[table.is_empty].iloc[0]
        self.assertEqual(int(empty.n_paired), 0)
        self.assertTrue(math.isnan(float(empty.mae_gain_min)))

    def test_exact_crossings_cover_pairs_and_conserve(self) -> None:
        self.assertEqual(len(self.crossings), len(PAIRS) * (1 + len(BANDS)) * 2)
        self.assertEqual(
            set(self.crossings.candidate), {candidate for candidate, _ in PAIRS}
        )
        for _, row in self.crossings.iterrows():
            self.assertEqual(int(row.net_within), int(row.entered) - int(row.left))
            self.assertEqual(
                int(row.net_within),
                int(row.candidate_within) - int(row.reference_within),
            )
            self.assertEqual(int(row.better + row.tied + row.worse), int(row.n_paired))
        primary = self.crossings[
            (self.crossings.candidate == PRIMARY[0])
            & (self.crossings.reference == PRIMARY[1])
        ]
        self.assertEqual(set(primary["slice"]), {"overall", "route_count"})
        self.assertEqual(set(primary.label), {"all", *BANDS})
        overall_five = self.crossings.query(
            "slice == 'overall' and threshold_min == 5 and candidate == 'v4_full'"
        )
        for reference, counts in {
            "v4_100k": (868, 658, 210),
            "v4_1m": (355, 340, 15),
        }.items():
            row = overall_five[overall_five.reference == reference].iloc[0]
            self.assertEqual((row.entered, row.left, row.net_within), counts)


class PublishedTableTests(unittest.TestCase):
    def test_tables_exist_and_match_expected_shape(self) -> None:
        groups = pd.read_csv(RESULTS / "paired_four_groups.csv")
        day_band = pd.read_csv(RESULTS / "day_band_pairs.csv")
        crossings = pd.read_csv(RESULTS / "exact_crossings.csv")
        self.assertEqual(groups.band.tolist(), BANDS)
        self.assertEqual(len(day_band), 28)
        self.assertEqual(len(crossings), 70)
        self.assertIn("weighted_contribution_seconds", groups)
        self.assertIn("n_paired", groups)
        self.assertAlmostEqual(
            float(groups.weighted_contribution_seconds.sum()),
            6.6369879804814635,
            places=10,
        )
        self.assertEqual(int(day_band.n_paired.sum()), 28000)


if __name__ == "__main__":
    unittest.main()
