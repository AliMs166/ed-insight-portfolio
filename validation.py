"""Replay 2025 Thursdays and select candidates before the first 2026 forecast."""

from pathlib import Path

import pandas as pd

from features import HISTORY, build_features, release_tables, training_examples
from metrics import score
from models import ALPHAS, GROUPS, baselines, regression
from study_data import load_weekly

SELECTION_DAY = pd.Timestamp("2025-12-25")
OUTPUT = Path(__file__).resolve().parent / "selection"


def replay(X, audit, tables):
    """Fit a fresh scaler and estimator for every candidate and Thursday."""
    targets = audit[(audit.split == "validation") & (audit.status == "eligible")]
    forecasts = []
    for week, row in targets.iterrows():
        train, labels = training_examples(X, audit, tables, row.issue)
        prediction = baselines(X.loc[week])
        for group, columns in GROUPS.items():
            for alpha in (None, *ALPHAS):
                name = f"linear_{group}" if alpha is None else f"ridge_{group}_{alpha}"
                pipeline = regression(alpha)
                pipeline.fit(train[columns], labels)
                prediction[name] = pipeline.predict(X.loc[[week], columns])[0]

        forecasts.append(dict(week=week, issue=row.issue, training_rows=len(train), **prediction))
    return pd.DataFrame(forecasts).set_index("week")


def evaluate(predictions, tables):
    """Use the same published outcomes for every model, including revisions to date."""
    actual = tables[SELECTION_DAY].visit_mean
    last_week = (SELECTION_DAY - pd.Timedelta(days=10)).strftime("%G-W%V")
    scored = predictions.loc[predictions.index <= last_week].join(actual.rename("actual"))
    scored = scored.dropna(subset=["actual"])
    results = []
    for name in predictions.columns.drop(["issue", "training_rows"]):
        errors = score(scored.actual, scored[name])
        family = "regression" if name.startswith(("linear_", "ridge_")) else "baseline"
        results.append(dict(model=name, family=family, weeks=len(scored), **errors))
    ranking = pd.DataFrame(results).sort_values("mae", kind="stable")
    return scored, ranking


def main():
    rows = load_weekly()
    history = pd.read_csv(HISTORY)
    history = history[history.published.str[:10] <= SELECTION_DAY.date().isoformat()]
    tables = release_tables(history)
    X, _, audit = build_features(rows[rows.week < "2026-W01"], tables)
    forecasts = replay(X, audit, tables)
    scored, ranking = evaluate(forecasts, tables)

    OUTPUT.mkdir(exist_ok=True)
    forecasts.join(scored["actual"]).to_csv(OUTPUT / "forecasts.csv")
    ranking.to_csv(OUTPUT / "scores.csv", index=False)
    winners = ranking.drop_duplicates("family")
    winners.to_csv(OUTPUT / "selected.csv", index=False)
    print(f"{len(forecasts)} forecasts per candidate, {len(scored)} scored as of {SELECTION_DAY.date()}")
    print(ranking.round(3).to_string(index=False))
    print("Selected for testing:", ", ".join(winners.model))


if __name__ == "__main__":
    main()
