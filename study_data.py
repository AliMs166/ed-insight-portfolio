"""Read only the two frozen, aggregate study inputs."""
import hashlib
from datetime import date
from pathlib import Path

import pandas as pd

DATA = Path(__file__).resolve().parent / "data"
ORIGINAL = DATA / "aktin_20261215T170402Z.csv"
HISTORY = DATA / "releases.csv"


def monday(week):
    return date.fromisoformat(f"{week}-1")


FIRST_WEEK = "2020-W01"
LAST_STUDY_WEEK = "2026-W49"


def validate(data, through=LAST_STUDY_WEEK):
    """Return a sorted copy with dates and reporting changes, or stop on bad data."""
    if data.empty:
        raise ValueError("No weekly observations found.")
    rows = data.copy()
    rows["monday"] = pd.to_datetime(rows["week"].map(monday))
    rows = rows.sort_values("monday", ignore_index=True)

    def reject(mask, reason):
        weeks = rows.loc[mask, "week"]
        if not weeks.empty:
            raise ValueError(f"{reason} at {', '.join(weeks)}")

    reject(rows["week"].duplicated(), "Duplicate week")
    # Include the study boundaries even if a first or last row has disappeared.
    start = min(monday(FIRST_WEEK), rows["monday"].min().date())
    end = max(monday(LAST_STUDY_WEEK), monday(through), rows["monday"].max().date())
    calendar = pd.date_range(start, end, freq="W-MON")
    missing = calendar.difference(rows["monday"])
    if len(missing):
        raise ValueError("Missing weeks: " + ", ".join(missing.strftime("%G-W%V")))

    for column in ["ed_count", "visit_mean", "los_mean", "los_reference", "los_difference"]:
        values = rows[column]
        if not pd.api.types.is_numeric_dtype(values):
            raise ValueError(f"Expected numbers in {column}")
        reject(values.isna(), f"Missing {column}")
        reject(values.abs() == float("inf"), f"Infinite {column}")
        if column != "los_difference":
            minimum = 11 if column == "ed_count" else 1
            reject(values < minimum, f"{column} below {minimum}")
    reject(rows["ed_count"] % 1 != 0, "Fractional ed_count")

    # Published means and differences can round independently to two decimals.
    gap = rows["los_mean"] - rows["los_reference"] - rows["los_difference"]
    reject(gap.abs().round(8) > 0.01, "Inconsistent los_difference")
    direction = rows["los_difference"].lt(0).map({True: "Abnahme", False: "Zunahme"})
    reject(rows["change"].isna() | rows["change"].ne(direction), "Invalid change")

    # The first week has no previous observation. Leave its change missing.
    rows["ed_change"] = rows["ed_count"].diff()
    return rows


def load_weekly():
    for path, expected in [
        (ORIGINAL, "058cb0726f37049325eef3841d97e223e43fc90d64a0bd10316c7fb5d1a8cff7"),
        (HISTORY, "56e84fba8a1516cbf02cf565d4adf8548cd50012dc8c01ca35614b4b4ca3dfb3"),
    ]:
        if hashlib.sha256(path.read_bytes()).hexdigest() != expected:
            raise ValueError(f"Unexpected study input: {path.name}")
    return validate(pd.read_csv(ORIGINAL).rename(columns={"date": "week"}))
