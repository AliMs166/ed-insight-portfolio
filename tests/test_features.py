"""Check the information boundary using the archived Thursday releases."""

import unittest

import pandas as pd

from features import HISTORY, build_features, history_window, release_tables, training_examples
from study_data import ORIGINAL, validate


class FeatureTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.rows = validate(pd.read_csv(ORIGINAL).rename(columns={"date": "week"}))
        cls.tables = release_tables(pd.read_csv(HISTORY))
        cls.X, cls.y, cls.audit = build_features(cls.rows, cls.tables)
        cls.day = pd.Timestamp("2026-11-26")

    def test_archived_example(self):
        row = self.X.loc["2026-W49"]
        self.assertEqual(len(row), 15)
        self.assertEqual(row.visits_lag_2, 777.5)
        self.assertAlmostEqual(row.rolling_mean_4, (754.61 + 776.2 + 798.3 + 777.5) / 4)
        self.assertEqual(row.ed_count_lag_2, 44)
        self.assertEqual(row.month, 12)
        self.assertEqual(self.y.loc["2026-W49"], 766.36)

    def test_cutoff_rejects_current_and_target_weeks(self):
        for lag in [1, 0]:
            with self.assertRaisesRegex(ValueError, "cutoff"):
                history_window(self.tables[self.day], pd.Timestamp("2026-11-30"), lag)

    def test_future_values_cannot_change_forecast(self):
        release = self.tables[self.day].copy()
        for week in ["2026-W48", "2026-W49"]:
            release.loc[week, ["visit_mean", "ed_count"]] = [9999, 99]
        tables = {**self.tables, self.day: release}
        X, _, _ = build_features(self.rows, tables)
        pd.testing.assert_frame_equal(X, self.X)
        release.loc["2026-W47", "visit_mean"] += 10
        changed, _, _ = build_features(self.rows.tail(1), tables)
        self.assertEqual(changed.iloc[0].visits_lag_2, 787.5)

    def test_later_revisions_do_not_change_training(self):
        modified = self.rows.copy()
        modified.loc[modified.week >= "2026-W01", ["visit_mean", "ed_count"]] = 999
        earlier = {d: table for d, table in self.tables.items() if d.year < 2026}
        X, _, _ = build_features(modified, earlier)
        train = self.audit.split == "train"
        pd.testing.assert_frame_equal(X[train], self.X[train])

    def test_missing_week_never_shifts_the_window(self):
        release = self.tables[self.day].drop("2026-W46")
        X, _, audit = build_features(self.rows, {**self.tables, self.day: release})
        self.assertTrue(pd.isna(X.loc["2026-W49", "rolling_mean_4"]))
        self.assertEqual(audit.loc["2026-W49", "status"], "required input missing")
        self.assertEqual(audit.loc["2026-W24", "status"], "latest week missing")

    def test_splits_and_label_cutoff(self):
        eligible = self.audit[self.audit.status == "eligible"]
        self.assertEqual(eligible.split.value_counts().to_dict(),
                         {"train": 70, "validation": 46, "test": 48})
        self.assertTrue((eligible.release_date <= eligible.issue).all())
        self.assertFalse(self.X.loc[eligible.index].isna().any().any())
        issue = self.audit.loc["2025-W01", "issue"]
        X, labels = training_examples(self.X, self.audit, self.tables, issue)
        self.assertEqual(len(X), 69)
        self.assertEqual(self.audit.loc["2024-W51", "status"], "latest week missing")
        self.assertEqual(labels.index[-1], "2024-W50")
        self.assertNotIn("2024-W52", labels.index)
        self.assertTrue(labels.index.equals(X.index))
