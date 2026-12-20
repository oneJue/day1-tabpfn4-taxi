"""Offline paired route-frequency audit for the NYC taxi case.

Primary contrast: full training history (``v4_full``) versus a random 100k
sample (``v4_100k``) on 28,000 identical test trips. Route bands come from the
full training history and are not model inputs. No hosted call is made.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from .data import DEFAULT_RESULTS, RUN_IDS
from .report import verify_output

MODELS = list(RUN_IDS)
META = (
    "row_id",
    "day",
    "actual_min",
    "pickup_zone",
    "dropoff_zone",
    "train_route_count",
)
BANDS = ["0", "1–9", "10–99", "100+"]
THRESHOLDS = (1, 5)
PRIMARY = ("v4_full", "v4_100k")
PAIRS = [
    PRIMARY,
    ("v4_1m", "v4_100k"),
    ("v4_full", "v4_1m"),
    ("v4_full", "route_mean"),
    ("v4_1m", "v35_1m"),
    ("v4_100k", "v4_recent100k"),
    ("v4_full", "v4_recent100k"),
]
COLORS = {"0": "#ABBBD1", "1–9": "#FFC749", "10–99": "#ABBBD1", "100+": "#82E1DB"}


def paired_errors(predictions: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Assign each directed route to a band and compute absolute errors."""
    frame = predictions.copy()
    missing = set(META).union(RUN_IDS) - set(frame)
    if missing:
        raise ValueError(f"Missing columns: {sorted(missing)}")
    if (
        frame.empty
        or frame[list(META)].isna().any().any()
        or not frame.row_id.is_unique
    ):
        raise ValueError("Expected nonempty input, complete metadata and unique row_id")
    pd.to_datetime(frame.day, format="%Y-%m-%d", errors="raise")
    count = pd.to_numeric(frame.train_route_count, errors="raise")
    if not frame.day.str.fullmatch(r"\d{4}-\d{2}-\d{2}").all() or not (
        np.isfinite(frame.actual_min).all()
        and np.isfinite(count).all()
        and (count >= 0).all()
        and (count % 1 == 0).all()
    ):
        raise ValueError(
            "Expected ISO dates, finite durations and integer route counts"
        )
    if (
        frame.groupby(["pickup_zone", "dropoff_zone"]).train_route_count.nunique().max()
        > 1
    ):
        raise ValueError("Inconsistent history counts within a directed route")
    frame["band"] = pd.Categorical(
        pd.cut(count, [-1, 0, 9, 99, np.inf], labels=BANDS),
        categories=BANDS,
        ordered=True,
    )
    errors = frame[MODELS].apply(pd.to_numeric).sub(frame.actual_min, axis=0).abs()
    if not np.isfinite(errors.to_numpy()).all():
        raise ValueError("This report requires finite predictions for all six runs")
    return frame, errors


def pair_metrics(
    frame: pd.DataFrame,
    errors: pd.DataFrame,
    candidate: str,
    reference: str,
    **scope: object,
) -> dict:
    """Paired gains and exact inclusive threshold crossings for one scope."""
    both = errors[[candidate, reference]].dropna()
    candidate_error, reference_error = both[candidate], both[reference]
    gain = reference_error - candidate_error
    row = {
        **scope,
        "candidate": candidate,
        "reference": reference,
        "n_test": len(frame),
        "n_paired": len(both),
        "candidate_mae_min": float(candidate_error.mean()) if len(both) else np.nan,
        "reference_mae_min": float(reference_error.mean()) if len(both) else np.nan,
        "mae_gain_min": float(gain.mean()) if len(both) else np.nan,
        "mae_gain_seconds": float(gain.mean()) * 60 if len(both) else np.nan,
        "better": int((gain > 0).sum()),
        "tied": int((gain == 0).sum()),
        "worse": int((gain < 0).sum()),
    }
    if row["better"] + row["tied"] + row["worse"] != row["n_paired"]:
        raise ValueError("Paired direction counts do not conserve")
    for threshold in THRESHOLDS:
        candidate_within = int((candidate_error <= threshold).sum())
        reference_within = int((reference_error <= threshold).sum())
        entered = int(
            ((candidate_error <= threshold) & (reference_error > threshold)).sum()
        )
        left = int(
            ((reference_error <= threshold) & (candidate_error > threshold)).sum()
        )
        net = candidate_within - reference_within
        if net != entered - left:
            raise ValueError("Threshold crossing identity failed")
        row.update(
            {
                f"candidate_within_{threshold}m": candidate_within,
                f"reference_within_{threshold}m": reference_within,
                f"entered_within_{threshold}m": entered,
                f"left_within_{threshold}m": left,
                f"net_within_{threshold}m": net,
                f"improved_ge_{threshold}m": int((gain >= threshold).sum()),
                f"worsened_ge_{threshold}m": int((gain <= -threshold).sum()),
            }
        )
    return row


def overall_pair(frame: pd.DataFrame, errors: pd.DataFrame) -> dict:
    return pair_metrics(frame, errors, *PRIMARY, slice="overall", label="all")


def _weighted_groups(table: pd.DataFrame, overall: dict) -> pd.DataFrame:
    table["weight"] = table.n_paired / overall["n_paired"]
    table["weighted_contribution_seconds"] = (
        table.weight * table.mae_gain_seconds.fillna(0)
    )
    if table.n_paired.sum() != overall["n_paired"] or not np.isclose(
        table.weighted_contribution_seconds.sum(), overall["mae_gain_seconds"]
    ):
        raise ValueError("Group counts or weighted gains do not conserve")
    return table


def four_groups(
    frame: pd.DataFrame, errors: pd.DataFrame, overall: dict
) -> pd.DataFrame:
    """Four ordered route bands, with frequency-weighted contributions."""
    rows = []
    for band in BANDS:
        group = frame[frame.band == band]
        rows.append(
            pair_metrics(
                group,
                errors.loc[group.index],
                *PRIMARY,
                slice="route_count",
                label=band,
                band=band,
            )
        )
    table = _weighted_groups(pd.DataFrame(rows), overall)
    table["share_of_overall_gain"] = (
        table.weighted_contribution_seconds / overall["mae_gain_seconds"]
    )
    return table


def day_band_table(
    frame: pd.DataFrame, errors: pd.DataFrame, overall: dict
) -> pd.DataFrame:
    """All day × band cells, retaining signed gains and empty cells."""
    rows = []
    for day in sorted(frame.day.unique()):
        for band in BANDS:
            group = frame[(frame.day == day) & (frame.band == band)]
            rows.append(
                pair_metrics(
                    group,
                    errors.loc[group.index],
                    *PRIMARY,
                    slice="day_band",
                    label=f"{day} × {band}",
                    day=day,
                    band=band,
                    is_empty=group.empty,
                )
            )
    return _weighted_groups(pd.DataFrame(rows), overall)


def exact_crossings(frame: pd.DataFrame, errors: pd.DataFrame) -> pd.DataFrame:
    """Overall and route-band threshold accounting for every paired model pair."""
    scopes = [("overall", "all", frame)]
    scopes += [("route_count", band, frame[frame.band == band]) for band in BANDS]
    rows = []
    for candidate, reference in PAIRS:
        for kind, label, group in scopes:
            pair = pair_metrics(
                group,
                errors.loc[group.index],
                candidate,
                reference,
                slice=kind,
                label=label,
            )
            for threshold in THRESHOLDS:
                rows.append(
                    {
                        "candidate": candidate,
                        "reference": reference,
                        "slice": kind,
                        "label": label,
                        "threshold_min": threshold,
                        "n_paired": pair["n_paired"],
                        "candidate_within": pair[f"candidate_within_{threshold}m"],
                        "reference_within": pair[f"reference_within_{threshold}m"],
                        "entered": pair[f"entered_within_{threshold}m"],
                        "left": pair[f"left_within_{threshold}m"],
                        "net_within": pair[f"net_within_{threshold}m"],
                        "improved_ge": pair[f"improved_ge_{threshold}m"],
                        "worsened_ge": pair[f"worsened_ge_{threshold}m"],
                        "better": pair["better"],
                        "tied": pair["tied"],
                        "worse": pair["worse"],
                        "mae_gain_min": pair["mae_gain_min"],
                    }
                )
    return pd.DataFrame(rows)


def plot_route_gains(groups: pd.DataFrame, overall: dict, path: Path) -> None:
    """Read each row across; bars use separate zero-based scales in seconds."""
    ink, muted, paper = "#FFF7E7", "#BDCEE4", "#091326"
    rare = groups.set_index("band").loc["1–9"]
    fig, ax = plt.subplots(figsize=(12.4, 5.95), facecolor=paper)
    fig.subplots_adjust(left=0.045, right=0.955, top=0.61, bottom=0.17)
    ax.set(xlim=(0, 100), ylim=(len(groups) - 0.5, -0.5))
    ax.axis("off")
    fig.text(
        0.045,
        0.91,
        f"TabPFN-4    /    NYC TAXI    /    {overall['n_paired']:,} TEST RIDES",
        family="monospace",
        color=COLORS["1–9"],
        fontsize=11,
    )
    fig.text(
        0.045,
        0.785,
        f"{rare.weight:.1%} of rides accounted for {rare.share_of_overall_gain:.0%} of the MAE drop",
        color=ink,
        fontsize=23,
        weight="bold",
    )
    fig.text(
        0.045,
        0.71,
        f"Random 100k → full history   ·   Mean absolute error fell by {overall['mae_gain_seconds']:.2f} seconds across all rides.",
        color=muted,
        fontsize=12,
    )
    for x, label in [
        (0, "Prior trips"),
        (14, "Test rides"),
        (32, "MAE drop per ride"),
        (69, "Contribution to total drop"),
    ]:
        ax.text(x, -0.71, label, fontsize=12, color=ink, weight="bold")
    for i, row in enumerate(groups.itertuples()):
        color = COLORS[row.band]
        ax.axhline(i - 0.5, color="#2A3A56", lw=0.8)
        ax.text(0, i, row.band, color=color, fontsize=14, va="center", weight="bold")
        ax.text(14, i, f"{row.n_paired:,}", color=ink, fontsize=13, va="center")
        ax.text(
            28,
            i,
            f"{row.weight:.1%}",
            color=muted,
            fontsize=11,
            ha="right",
            va="center",
        )
        for x, value, maximum, digits in [
            (32, row.mae_gain_seconds, groups.mae_gain_seconds.max(), 1),
            (
                69,
                row.weighted_contribution_seconds,
                groups.weighted_contribution_seconds.max(),
                2,
            ),
        ]:
            ax.barh(i, 20, height=0.23, left=x, color="#22324B")
            ax.barh(i, 20 * value / maximum, height=0.23, left=x, color=color)
            ax.text(
                x + 31,
                i,
                f"{value:.{digits}f} s",
                va="center",
                ha="right",
                weight="bold",
                fontsize=13,
                color=color,
            )
    ax.axhline(len(groups) - 0.5, color="#2A3A56", lw=0.8)
    fig.text(
        0.045,
        0.07,
        "Prior trips count the same pickup → destination zone pair.    Contribution = MAE drop per ride × share of rides.",
        fontsize=10.5,
        color=muted,
    )
    fig.savefig(path, dpi=240, facecolor=paper)
    plt.close(fig)


def print_findings(
    summary: dict, overall: dict, groups: pd.DataFrame, crossings: pd.DataFrame
) -> None:
    """Use the same random baseline for both steps of the five-minute comparison."""
    runs = {run["id"]: run for run in summary["runs"]}
    base, million, full, previous = (
        runs[key] for key in ("v4_100k", "v4_1m", "v4_full", "v35_1m")
    )
    if not (
        million["train_rows"] == previous["train_rows"] == 1_000_000
        and million["train_row_ids_sha256"] == previous["train_row_ids_sha256"]
        and million["n_estimators"] == previous["n_estimators"] == 2
        and million["features"] == previous["features"] == summary["features"]
    ):
        raise ValueError("Unmatched v4/v3.5 benchmark")
    net = (
        crossings.query(
            "slice == 'overall' and threshold_min == 5 and reference == 'v4_100k'"
        )
        .set_index("candidate")
        .net_within
    )
    first, total = net["v4_1m"], net["v4_full"]
    rare = groups.set_index("band").loc["1–9"]
    sampling_gain = 60 * (runs["v4_recent100k"]["mae"] - base["mae"])
    print(f"Verified {len(runs)} runs on {overall['n_paired']:,} paired rides.")
    print(
        f"Random 100k → full: RMSE {base['rmse']:.3f} → {full['rmse']:.3f} min "
        f"(down {1 - full['rmse'] / base['rmse']:.1%}); MAE down {overall['mae_gain_seconds']:.1f} s."
    )
    print(f"Latest → random 100k: MAE down {sampling_gain:.0f} s.")
    print(
        f"Routes seen 1–9 times: MAE down {rare.mae_gain_min:.2f} min with full history vs. random 100k; "
        f"{rare.weight:.1%} of rides accounted for {rare.share_of_overall_gain:.0%} of the overall MAE drop."
    )
    print(
        f"Misses over 5 min: 1M captured {first}/{total} ({first / total:.0%}) of the net reduction; "
        f"full history reduced misses by another {total - first} "
        f"({million['seconds']:.1f} → {full['seconds']:.1f} s per batch)."
    )
    print(
        f"Same 1M trips: v4 {million['seconds']:.1f} s vs v3.5 {previous['seconds']:.1f} s "
        f"({previous['seconds'] / million['seconds']:.1f}× as fast, {million['tokens'] / previous['tokens']:.0f}× the tokens)."
    )


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results-dir", type=Path, default=DEFAULT_RESULTS)
    args = parser.parse_args(argv)
    results = args.results_dir

    summary, predictions = verify_output(results)
    if [run["id"] for run in summary["runs"]] != MODELS:
        raise ValueError("Expected six runs in published order")

    frame, errors = paired_errors(predictions)
    overall = overall_pair(frame, errors)
    groups = four_groups(frame, errors, overall)
    day_band = day_band_table(frame, errors, overall)
    crossings = exact_crossings(frame, errors)
    figures = results / "figures"
    figures.mkdir(parents=True, exist_ok=True)
    groups.to_csv(results / "paired_four_groups.csv", index=False)
    day_band.to_csv(results / "day_band_pairs.csv", index=False)
    crossings.to_csv(results / "exact_crossings.csv", index=False)
    plot_route_gains(groups, overall, figures / "route_gains.png")
    print_findings(summary, overall, groups, crossings)


if __name__ == "__main__":
    main()
