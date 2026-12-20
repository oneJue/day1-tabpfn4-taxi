"""Frozen run evidence and narration loaded by the taxi film."""

from __future__ import annotations

import csv
import gzip
import json
import math
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "cases" / "taxi" / "results"
SUMMARY_PATH = RESULTS / "summary.json"
PREDICTIONS_PATH = RESULTS / "predictions.csv.gz"
NARRATION_PATH = ROOT / "media" / "narration.json"

EXPECTED_CHAPTERS = 7
EXPECTED_TEST_ROWS = 28_000
EXPECTED_DAYS = 7
EXPECTED_ROWS_PER_DAY = 4_000

# ---------------------------------------------------------------------------
# Frozen evidence


@dataclass(frozen=True)
class RunStats:
    id: str
    rows: int
    seconds: float
    mae: float
    rmse: float
    tokens: int
    train_hash: str
    test_hash: str
    estimators: int | None


@dataclass(frozen=True)
class PairStats:
    candidate: str
    reference: str
    n_pairs: int
    candidate_mae: float
    reference_mae: float
    gain_min: float
    entered_5m: int
    left_5m: int

    @property
    def gain_seconds(self) -> float:
        return self.gain_min * 60.0

    @property
    def net_5m(self) -> int:
        return self.entered_5m - self.left_5m


@dataclass(frozen=True)
class RideExample:
    """One actual held-out row, selected deterministically for the closing scene."""

    row_id: int
    sample_min: float
    estimated_min: float
    actual_min: float
    route_history: int
    pickup_zone: int
    destination_zone: int


@dataclass(frozen=True)
class BenchmarkStats:
    """The like-for-like v4/v3.5 batch benchmark, validated before display."""

    train_rows: int
    test_rows: int
    v4_seconds: float
    v35_seconds: float
    v4_tokens: int
    v35_tokens: int
    train_hash: str
    test_hash: str
    estimators: int

    @property
    def speedup(self) -> float:
        return self.v35_seconds / self.v4_seconds

    @property
    def token_multiple(self) -> float:
        return self.v4_tokens / self.v35_tokens


@dataclass(frozen=True)
class TaxiEvidence:
    test_rows: int
    test_days: tuple[str, ...]
    rows_per_day: int
    train_rows: int
    runs: dict[str, RunStats]
    full_vs_100k: PairStats
    full_vs_1m: PairStats
    at_1m_vs_100k: PairStats
    random_vs_recent: PairStats
    rare: PairStats
    mid: PairStats
    common: PairStats
    unseen: PairStats
    rare_contrib_s: float
    mid_contrib_s: float
    common_contrib_s: float
    unseen_contrib_s: float
    rare_by_day: tuple[tuple[str, int, float], ...]
    ride_example: RideExample
    benchmark: BenchmarkStats

    @property
    def overall_gain_s(self) -> float:
        return self.full_vs_100k.gain_seconds


EXPECTED_EXAMPLE_ROW_ID = 2_148_616
EXPECTED_EXAMPLE_ESTIMATE = 19.660466850318983
EXPECTED_EXAMPLE_ACTUAL = 16.416666666666668
EXPECTED_BENCHMARK_TRAIN_HASH = (
    "9ef9c061e836b4cf1133ec703eaa8c29a84888c43d68a7801ff96b4c74e1668a"
)
EXPECTED_BENCHMARK_TEST_HASH = (
    "4826d4b3b26c0e94d5ec81b38ef3e70ee525905e0885927643790aa781032ad9"
)


def _load_summary() -> dict:
    return json.loads(SUMMARY_PATH.read_text(encoding="utf-8"))


def _load_prediction_columns() -> dict[str, list[float]]:
    required = {
        "row_id",
        "actual_min",
        "train_route_count",
        "pickup_zone",
        "dropoff_zone",
        "v4_100k",
        "v4_1m",
        "v4_full",
        "v4_recent100k",
        "v35_1m",
    }
    values: dict[str, list[float]] = {name: [] for name in required}
    with gzip.open(PREDICTIONS_PATH, "rt", encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        if reader.fieldnames is None or not required.issubset(reader.fieldnames):
            raise ValueError("taxi predictions are missing required evidence columns")
        for row in reader:
            for name in required:
                values[name].append(float(row[name]))
    return values


def _pair_errors(
    actual: list[float],
    candidate_values: list[float],
    reference_values: list[float],
    mask: list[bool],
) -> tuple[list[float], list[float]]:
    candidate_error: list[float] = []
    reference_error: list[float] = []
    for enabled, truth, cand, ref in zip(
        mask, actual, candidate_values, reference_values
    ):
        if enabled:
            candidate_error.append(abs(float(cand) - float(truth)))
            reference_error.append(abs(float(ref) - float(truth)))
    return candidate_error, reference_error


def _pair(
    columns: dict[str, list[float]],
    candidate: str,
    reference: str,
    mask: list[bool] | None = None,
) -> PairStats:
    actual = columns["actual_min"]
    candidate_values = columns[candidate]
    reference_values = columns[reference]
    if not (len(actual) == len(candidate_values) == len(reference_values)):
        raise ValueError("taxi prediction columns have inconsistent lengths")
    if mask is None:
        mask = [True] * len(actual)

    candidate_error, reference_error = _pair_errors(
        actual, candidate_values, reference_values, mask
    )
    count = len(candidate_error)
    if not count:
        raise ValueError(f"no paired rides for {candidate} vs {reference}")
    total_candidate = sum(candidate_error)
    total_reference = sum(reference_error)
    gain = (total_reference - total_candidate) / count
    entered = sum(
        1
        for cand, ref in zip(candidate_error, reference_error)
        if cand <= 5.0 and ref > 5.0
    )
    left = sum(
        1
        for cand, ref in zip(candidate_error, reference_error)
        if ref <= 5.0 and cand > 5.0
    )
    return PairStats(
        candidate=candidate,
        reference=reference,
        n_pairs=count,
        candidate_mae=total_candidate / count,
        reference_mae=total_reference / count,
        gain_min=gain,
        entered_5m=entered,
        left_5m=left,
    )


def _saved_metrics(columns: dict[str, list[float]], run_id: str) -> tuple[float, float]:
    actual = columns["actual_min"]
    predicted = columns[run_id]
    if len(actual) != len(predicted) or not actual:
        raise ValueError(f"{run_id} predictions have inconsistent length")
    absolute_error = 0.0
    squared_error = 0.0
    for truth, estimate in zip(actual, predicted):
        error = float(estimate) - float(truth)
        absolute_error += abs(error)
        squared_error += error * error
    return absolute_error / len(actual), math.sqrt(squared_error / len(actual))


def _validate_benchmark(summary: dict, summary_runs: dict[str, dict]) -> BenchmarkStats:
    v4 = summary_runs["v4_1m"]
    v35 = summary_runs["v35_1m"]
    if v4.get("model") != "v4" or v35.get("model") != "v3.5":
        raise ValueError("batch benchmark must compare v4 with v3.5")
    if not (int(v4["train_rows"]) == int(v35["train_rows"]) == 1_000_000):
        raise ValueError("batch benchmark does not use the same million training rows")
    if v4["train_row_ids_sha256"] != v35["train_row_ids_sha256"]:
        raise ValueError("batch benchmark training hashes differ")
    if v4["train_row_ids_sha256"] != EXPECTED_BENCHMARK_TRAIN_HASH:
        raise ValueError("batch benchmark training hash is not the frozen 1M sample")
    if v4["test_row_ids_sha256"] != v35["test_row_ids_sha256"]:
        raise ValueError("batch benchmark test hashes differ")
    if not (
        v4["test_row_ids_sha256"]
        == v35["test_row_ids_sha256"]
        == summary["test_row_ids_sha256"]
        == EXPECTED_BENCHMARK_TEST_HASH
    ):
        raise ValueError("batch benchmark test hash is not the frozen held-out set")
    if (
        v4.get("raw_sha256") != v35.get("raw_sha256")
        or v4.get("raw_sha256") != summary["raw_sha256"]
    ):
        raise ValueError("batch benchmark raw-data hashes differ")
    if (
        v4.get("features") != v35.get("features")
        or v4.get("features") != summary["features"]
    ):
        raise ValueError("batch benchmark feature protocols differ")
    if v4.get("categorical_feature_indices") != v35.get("categorical_feature_indices"):
        raise ValueError("batch benchmark categorical feature protocols differ")
    if not (v4.get("n_estimators") == v35.get("n_estimators") == 2):
        raise ValueError("batch benchmark must use two estimators for both models")
    if not (
        v4.get("random_state") == v35.get("random_state") == summary["random_state"]
    ):
        raise ValueError("batch benchmark random states differ")
    v4_seconds = float(v4["seconds"])
    v35_seconds = float(v35["seconds"])
    if v4_seconds <= 0.0 or v35_seconds <= 0.0:
        raise ValueError("batch benchmark is missing measured seconds")
    v4_tokens = int(v4["tokens"])
    v35_tokens = int(v35["tokens"])
    if v4_tokens <= 0 or v35_tokens <= 0:
        raise ValueError("batch benchmark is missing measured token charges")
    benchmark = BenchmarkStats(
        train_rows=int(v4["train_rows"]),
        test_rows=int(summary["test_rows"]),
        v4_seconds=v4_seconds,
        v35_seconds=v35_seconds,
        v4_tokens=v4_tokens,
        v35_tokens=v35_tokens,
        train_hash=v4["train_row_ids_sha256"],
        test_hash=v4["test_row_ids_sha256"],
        estimators=int(v4["n_estimators"]),
    )
    if abs(benchmark.speedup - 11.7) > 0.05:
        raise ValueError("unexpected v4/v3.5 batch-time ratio")
    if abs(benchmark.token_multiple - 2.0) > 1e-12:
        raise ValueError("unexpected v4/v3.5 token-charge multiple")
    return benchmark


@lru_cache(maxsize=1)
def load_evidence() -> TaxiEvidence:
    summary = _load_summary()
    columns = _load_prediction_columns()
    counts = [int(value) for value in columns["train_route_count"]]
    total = len(counts)

    summary_runs = {entry["id"]: entry for entry in summary["runs"]}
    runs = {
        entry["id"]: RunStats(
            id=entry["id"],
            rows=int(entry["train_rows"]),
            seconds=float(entry["seconds"] or 0.0),
            mae=float(entry["mae"]),
            rmse=float(entry["rmse"]),
            tokens=int(entry["tokens"] or 0),
            train_hash=str(entry["train_row_ids_sha256"]),
            test_hash=str(entry["test_row_ids_sha256"]),
            estimators=None
            if entry.get("n_estimators") is None
            else int(entry["n_estimators"]),
        )
        for entry in summary["runs"]
    }
    required_runs = {
        "v4_100k",
        "v4_1m",
        "v4_full",
        "v4_recent100k",
        "v35_1m",
    }
    if not required_runs.issubset(runs):
        raise ValueError("taxi summary is missing a required frozen run")

    full_vs_100k = _pair(columns, "v4_full", "v4_100k")
    full_vs_1m = _pair(columns, "v4_full", "v4_1m")
    at_1m_vs_100k = _pair(columns, "v4_1m", "v4_100k")
    random_vs_recent = _pair(columns, "v4_100k", "v4_recent100k")
    rare = _pair(columns, "v4_full", "v4_100k", [1 <= count <= 9 for count in counts])
    mid = _pair(columns, "v4_full", "v4_100k", [10 <= count <= 99 for count in counts])
    common = _pair(columns, "v4_full", "v4_100k", [count >= 100 for count in counts])
    unseen = _pair(columns, "v4_full", "v4_100k", [count == 0 for count in counts])

    for run_id in ("v4_100k", "v4_1m", "v4_full", "v4_recent100k", "v35_1m"):
        measured_mae, measured_rmse = _saved_metrics(columns, run_id)
        if abs(measured_mae - runs[run_id].mae) > 1e-8:
            raise ValueError(f"{run_id} MAE does not match its saved summary")
        if abs(measured_rmse - runs[run_id].rmse) > 1e-8:
            raise ValueError(f"{run_id} RMSE does not match its saved summary")
    if abs(full_vs_100k.candidate_mae - runs["v4_full"].mae) > 1e-8:
        raise ValueError("v4_full evidence does not match its saved summary")
    if abs(full_vs_100k.reference_mae - runs["v4_100k"].mae) > 1e-8:
        raise ValueError("v4_100k evidence does not match its saved summary")
    if abs(full_vs_1m.reference_mae - runs["v4_1m"].mae) > 1e-8:
        raise ValueError("v4_1m evidence does not match its saved summary")
    if abs(at_1m_vs_100k.candidate_mae - runs["v4_1m"].mae) > 1e-8:
        raise ValueError("v4_1m vs 100k evidence does not match its saved summary")

    rare_indices = [index for index, count in enumerate(counts) if 1 <= count <= 9]
    if not rare_indices:
        raise ValueError("no held-out rides on routes seen 1-9 times")
    example_index = min(rare_indices, key=lambda index: int(columns["row_id"][index]))
    ride_example = RideExample(
        row_id=int(columns["row_id"][example_index]),
        sample_min=float(columns["v4_100k"][example_index]),
        estimated_min=float(columns["v4_full"][example_index]),
        actual_min=float(columns["actual_min"][example_index]),
        route_history=counts[example_index],
        pickup_zone=int(columns["pickup_zone"][example_index]),
        destination_zone=int(columns["dropoff_zone"][example_index]),
    )
    if (
        ride_example.row_id != EXPECTED_EXAMPLE_ROW_ID
        or abs(ride_example.estimated_min - EXPECTED_EXAMPLE_ESTIMATE) > 1e-9
        or abs(ride_example.actual_min - EXPECTED_EXAMPLE_ACTUAL) > 1e-9
        or ride_example.route_history != 3
    ):
        raise ValueError(
            "closing held-out ride does not match the frozen rare-route example"
        )

    benchmark = _validate_benchmark(summary, summary_runs)

    days = tuple(sorted(summary["test_eligible_by_day"]))
    if (
        total != EXPECTED_TEST_ROWS
        or len(days) != EXPECTED_DAYS
        or any(
            int(summary["test_eligible_by_day"][day]) < EXPECTED_ROWS_PER_DAY
            for day in days
        )
        or rare.n_pairs != 507
        or common.n_pairs != 25_940
    ):
        raise ValueError("unexpected test-week evidence")

    with (RESULTS / "day_band_pairs.csv").open(encoding="utf-8", newline="") as handle:
        rare_by_day = tuple(
            sorted(
                (r["day"], int(r["n_paired"]), float(r["mae_gain_min"]))
                for r in csv.DictReader(handle)
                if r["band"] == "1–9"
                and (r["candidate"], r["reference"]) == ("v4_full", "v4_100k")
            )
        )
    if (
        tuple(d for d, _, _ in rare_by_day) != days
        or sum(n for _, n, _ in rare_by_day) != rare.n_pairs
        or not math.isclose(
            sum(n * g for _, n, g in rare_by_day) / rare.n_pairs,
            rare.gain_min,
            abs_tol=1e-9,
        )
    ):
        raise ValueError("daily rare-route gains do not reconcile with the saved rides")
    readiness = 1.0 / total
    return TaxiEvidence(
        test_rows=total,
        test_days=days,
        rows_per_day=EXPECTED_ROWS_PER_DAY,
        train_rows=int(summary["train_rows"]),
        runs=runs,
        full_vs_100k=full_vs_100k,
        full_vs_1m=full_vs_1m,
        at_1m_vs_100k=at_1m_vs_100k,
        random_vs_recent=random_vs_recent,
        rare=rare,
        mid=mid,
        common=common,
        unseen=unseen,
        rare_contrib_s=rare.gain_seconds * rare.n_pairs * readiness,
        mid_contrib_s=mid.gain_seconds * mid.n_pairs * readiness,
        common_contrib_s=common.gain_seconds * common.n_pairs * readiness,
        unseen_contrib_s=unseen.gain_seconds * unseen.n_pairs * readiness,
        rare_by_day=rare_by_day,
        ride_example=ride_example,
        benchmark=benchmark,
    )


# ---------------------------------------------------------------------------
# Film interface


@dataclass(frozen=True)
class Film:
    v: TaxiEvidence
    script: list[list[str]]


def _validate_narration(raw, path: Path) -> list[list[str]]:
    if not isinstance(raw, list) or len(raw) != EXPECTED_CHAPTERS:
        raise ValueError(f"{path}: expected a list of {EXPECTED_CHAPTERS} chapters")
    script: list[list[str]] = []
    for chapter_index, chapter in enumerate(raw):
        if not isinstance(chapter, list) or not chapter:
            raise ValueError(
                f"{path}: chapter {chapter_index + 1} must be a non-empty list"
            )
        lines: list[str] = []
        for line_index, line in enumerate(chapter):
            if not isinstance(line, str) or not line.strip():
                raise ValueError(
                    f"{path}: chapter {chapter_index + 1}, beat {line_index + 1} "
                    "must be a non-empty literal string"
                )
            if "{" in line or "}" in line:
                raise ValueError(
                    f"{path}: chapter {chapter_index + 1}, beat {line_index + 1} "
                    "contains a format placeholder; narration must be literal text"
                )
            lines.append(line)
        script.append(lines)
    return script


def load_film(narration_path: Path | str | None = None) -> Film:
    """Load frozen taxi evidence and the literal seven-chapter narration."""
    path = Path(narration_path) if narration_path is not None else NARRATION_PATH
    if not path.is_file():
        raise FileNotFoundError(f"missing narration file: {path}")
    raw = json.loads(path.read_text(encoding="utf-8"))
    script = _validate_narration(raw, path)
    return Film(v=load_evidence(), script=script)
