"""Replay the two locked models, then score against the original study snapshot."""

from pathlib import Path

import pandas as pd

from features import HISTORY, build_features, release_tables, training_examples
from intervals import WINDOW, interval_score, margin
from metrics import score
from models import EXTENDED, regression
from study_data import load_weekly

ROOT = Path(__file__).resolve().parent
OUTPUT = ROOT / "results"
BASE, RIDGE = "mean_4", "ridge_extended_10"


def inputs():
    previous = ROOT / "selection"
    if set(pd.read_csv(previous / "selected.csv").model) != {BASE, RIDGE}:
        raise ValueError("Expected the locked four-week and extended Ridge 10 models.")
    seed = pd.read_csv(previous / "forecasts.csv", index_col="week")[[BASE, RIDGE]]
    rows = load_weekly()
    tables = release_tables(pd.read_csv(HISTORY))
    X, _, audit = build_features(rows, tables)
    return X, audit, tables, seed, rows.set_index("week")


def replay(X, audit, tables, seed):
    """History stores predictions as issued. Refresh their observed labels each Thursday."""
    history = seed.copy()
    forecasts = []
    targets = audit[(audit.split == "test") & (audit.status == "eligible")]
    for week, row in targets.iterrows():
        train, labels = training_examples(X, audit, tables, row.issue)
        model = regression(10).fit(train[EXTENDED], labels)
        predictions = {BASE: X.loc[week, "rolling_mean_4"],
                       RIDGE: model.predict(X.loc[[week], EXTENDED])[0]}

        # Labels already enforce both the archive and scheduled reporting cutoff.
        past = history.join(labels.rename("observed"), how="inner").sort_index().tail(WINDOW)
        if len(past) != WINDOW:
            raise ValueError(f"Insufficient calibration history for {week}")
        for name, prediction in predictions.items():
            radius = margin(past[name] - past.observed)
            forecasts.append(dict(week=week, issue=row.issue, model=name,
                                  training_rows=len(train), latest_required=row.latest_required,
                                  calibration_n=len(past), calibration_start=past.index[0],
                                  calibration_end=past.index[-1], forecast=prediction,
                                  lower=prediction - radius, upper=prediction + radius))
        history.loc[week] = predictions
    return pd.DataFrame(forecasts)


def diagnostics(predictions, rows):
    """Only here do we use frozen target observations and reporting counts."""
    p = predictions.join(rows[["visit_mean", "ed_count", "ed_change"]], on="week")
    p = p.rename(columns={"visit_mean": "actual"})
    p["error"] = p.forecast - p.actual
    p["absolute_error"] = p.error.abs()
    p["covered"] = p.actual.between(p.lower, p.upper)
    p["width"] = p.upper - p.lower
    p["interval_score"] = interval_score(p.actual, p.lower, p.upper)
    p["participation"] = p.ed_change.ne(0).map({True: "changed", False: "stable"})
    summaries = []
    for name, group in p.groupby("model"):
        result = dict(model=name, weeks=len(group), **score(group.actual, group.forecast),
                      covered=group.covered.sum(), coverage=group.covered.mean(),
                      mean_width=group.width.mean(), interval_score=group.interval_score.mean())
        # Insert W24 as a blank so W23 and W25 are never treated as consecutive.
        errors = group.set_index("week").error.reindex(rows.index)
        for lag in (1, 2):
            result[f"lag{lag}"] = errors.autocorr(lag)
            result[f"lag{lag}_pairs"] = (errors.notna() & errors.shift(lag).notna()).sum()
        summaries.append(result)
    return p, pd.DataFrame(summaries).set_index("model")


def winner(ridge_mae, baseline_mae):
    return RIDGE if ridge_mae < baseline_mae else BASE


def main():
    X, audit, tables, seed, rows = inputs()
    predictions = replay(X, audit, tables, seed)
    p, summary = diagnostics(predictions, rows)
    excluded = audit[(audit.split == "test") & (audit.status != "eligible")]
    grouped = p.groupby(["participation", "model"]).absolute_error.agg(weeks="size", mae="mean")
    paired = p.pivot(index="week", columns="model", values="absolute_error")
    paired["ridge_advantage"] = paired[BASE] - paired[RIDGE]
    worst = p.sort_values("absolute_error", ascending=False).groupby("model").head(5)

    OUTPUT.mkdir(exist_ok=True)
    p.to_csv(OUTPUT / "forecasts.csv", index=False)
    summary.to_csv(OUTPUT / "scores.csv")
    paired.to_csv(OUTPUT / "paired.csv")
    grouped.to_csv(OUTPUT / "participation.csv")
    worst.to_csv(OUTPUT / "largest_errors.csv", index=False)
    excluded.to_csv(OUTPUT / "excluded.csv")
    print(summary.round(4).to_string())
    print(grouped.round(2))
    print("Excluded:", excluded.index.tolist())
    print("Ridge wins:", (paired.ridge_advantage > 0).sum(), "Ties:", (paired.ridge_advantage == 0).sum())
    print("Selected:", winner(summary.loc[RIDGE, "mae"], summary.loc[BASE, "mae"]))


if __name__ == "__main__":
    main()
