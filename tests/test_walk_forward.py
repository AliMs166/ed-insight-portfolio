"""Verify release dates, training labels and comparisons on identical weeks."""

import unittest

import pandas as pd

from features import HISTORY, build_features, release_tables, training_examples
from study_data import ORIGINAL, validate


class ReplayTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        rows = validate(pd.read_csv(ORIGINAL).rename(columns={"date": "week"}))
        cls.tables = release_tables(pd.read_csv(HISTORY))
        cls.X, _, cls.audit = build_features(rows[rows.week < "2026-W01"], cls.tables)

    def test_training_expands_only_after_publication(self):
        issue = self.audit.loc["2025-W04", "issue"]
        X, y = training_examples(self.X, self.audit, self.tables, issue)
        self.assertEqual(X.index[-1], "2025-W02")
        self.assertEqual(y.iloc[-1], self.tables[issue].loc["2025-W02", "visit_mean"])
        self.assertNotIn("2025-W03", X.index)

    def test_forecasts_and_cutoff(self):
        from validation import replay, evaluate
        predictions = replay(self.X, self.audit, self.tables)
        self.assertEqual(len(predictions), 46)
        self.assertEqual(predictions.iloc[0].training_rows, 69)
        self.assertNotIn("2025-W07", predictions.index)
        self.assertIn("2025-W52", predictions.index)
        scored, ranking = evaluate(predictions, self.tables)
        self.assertEqual(len(scored), 45)
        self.assertNotIn("2025-W52", scored.index)
        self.assertEqual(len(ranking), 13)
        self.assertFalse(ranking.isna().any().any())
        self.assertEqual(scored.loc["2025-W01", "actual"],
                         self.tables[pd.Timestamp("2025-12-25")].loc["2025-W01", "visit_mean"])

    def test_future_releases_cannot_change_validation(self):
        from validation import replay
        sample = self.audit.loc[:"2025-W01"]
        first = sample.iloc[-1].issue
        truncated = {d: t for d, t in self.tables.items() if d <= first}
        X = self.X.loc[sample.index]
        pd.testing.assert_frame_equal(replay(X, sample, truncated), replay(X, sample, self.tables))
