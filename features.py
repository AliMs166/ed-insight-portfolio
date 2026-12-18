"""Build one forecast per target Monday using Thursday's archived observations."""

from bisect import bisect_right

import numpy as np
import pandas as pd

from study_data import DATA, HISTORY, load_weekly


def release_tables(history):
    """Keep the final commit of each Berlin publication day."""
    tables = {}
    timestamps = [pd.Timestamp(value) for value in history.published.unique()]
    if any(pd.isna(stamp) or stamp.tzinfo is None for stamp in timestamps):
        raise ValueError("Release timestamps require a timezone.")
    berlin = pd.to_datetime(history.published, utc=True, format="ISO8601").dt.tz_convert("Europe/Berlin")
    for stamp, rows in history.groupby(berlin):
        if rows.week.duplicated().any() or rows.commit.nunique() != 1:
            raise ValueError(f"Ambiguous release at {stamp}")
        tables[stamp.tz_localize(None).normalize()] = rows.set_index("week")
    return tables


def history_window(release, target, lag=2):
    """Request exact calendar weeks. A gap stays missing instead of shifting rows."""
    issue = target - pd.Timedelta(days=4)
    latest = target - pd.Timedelta(weeks=lag)
    if latest + pd.Timedelta(days=10) > issue:
        raise ValueError("Observation would be published after the forecast cutoff")
    dates = pd.date_range(end=latest, periods=53 - lag, freq="7D")
    return release.reindex(dates.strftime("%G-W%V"))


def predictors(window, target):
    visits = window.visit_mean
    counts = window.ed_count
    recent = visits.tail(4)
    mean4 = recent.mean(skipna=False)
    thursday = target + pd.Timedelta(days=3)
    year, week, _ = thursday.isocalendar()
    weeks_in_year = pd.Timestamp(year, 12, 28).isocalendar().week
    angle = 2 * np.pi * (week - 1) / weeks_in_year

    return {
        "visits_lag_2": visits.iloc[-1],
        "visits_lag_3": visits.iloc[-2],
        "visits_lag_4": visits.iloc[-3],
        "visits_lag_52": visits.iloc[0],
        "rolling_mean_4": mean4,
        "rolling_mean_8": visits.tail(8).mean(skipna=False),
        "rolling_std_4": recent.std(skipna=False),
        "visits_change_1": visits.iloc[-1] - visits.iloc[-2],
        "visits_vs_mean_4": visits.iloc[-1] - mean4,
        "month": thursday.month,
        "week_of_year": week,
        "week_sin": np.sin(angle),
        "week_cos": np.cos(angle),
        "ed_count_lag_2": counts.iloc[-1],
        "ed_count_change": counts.iloc[-1] - counts.iloc[-2],
    }


def build_features(rows, tables):
    """Return separate predictors, frozen evaluation outcomes and audit information."""
    frozen = rows.set_index("week")
    inputs, audit = [], []
    days = sorted(tables)
    # Build the shared calendar once. Positions come from dates, never from row counts.
    if not frozen.empty:
        dates = pd.date_range(frozen.monday.min() - pd.Timedelta(weeks=52),
                              frozen.monday.max(), freq="7D")
        weeks = dates.strftime("%G-W%V")
    for week, target in frozen.monday.items():
        issue = target - pd.Timedelta(days=4)
        position = bisect_right(days, issue)
        day = days[position-1] if position else None
        release = tables[day] if day is not None else frozen
        end = dates.get_loc(target)
        window = release.reindex(weeks[end-52:end-1])  # Inclusive lags 52 through 2
        values = predictors(window, target)
        inputs.append(values)

        status = "eligible"
        if window.index[0] < "2020-W01":
            status = "insufficient history"
        elif day is None:
            status = "approximation only"
        elif pd.isna(values["visits_lag_2"]):
            status = "latest week missing"
        elif pd.isna(list(values.values())).any():
            status = "required input missing"

        split = "train"
        if week >= "2026-W01":
            split = "test"
        elif week >= "2025-W01":
            split = "validation"
        audit.append(dict(split=split, issue=issue, latest_required=window.index[-1],
                          latest_available=window.visit_mean.last_valid_index() if day is not None else "",
                          release_date=day, commit=release.commit.iloc[0] if day is not None else "",
                          status=status))
    return (pd.DataFrame(inputs, index=frozen.index), frozen.visit_mean.copy(),
            pd.DataFrame(audit, index=frozen.index))


def training_examples(X, audit, tables, issue):
    """Only train on labels already observed in the release available at issue."""
    day = max(date for date in tables if date <= issue)
    labels = tables[day].visit_mean.reindex(X.index)
    cutoff = (issue - pd.Timedelta(days=10)).strftime("%G-W%V")
    # Earlier targets from any split can join only after their labels arrive.
    keep = audit.status == "eligible"
    keep &= labels.notna() & (audit.issue < issue)
    keep &= X.index <= cutoff
    return X.loc[keep], labels.loc[keep]


if __name__ == "__main__":
    rows = load_weekly()
    tables = release_tables(pd.read_csv(HISTORY))
    X, outcomes, audit = build_features(rows[rows.week <= "2026-W49"], tables)
    audit.to_csv(DATA / "feature_audit.csv")
    print(pd.crosstab(audit.split, audit.status).to_string())
    print("W49 worked example")
    print(X.loc["2026-W49"].round(4))
    print(audit.loc["2026-W49"])
    print("Training examples at first validation issue:",
          len(training_examples(X, audit, tables, audit.loc["2025-W01", "issue"])[0]))
