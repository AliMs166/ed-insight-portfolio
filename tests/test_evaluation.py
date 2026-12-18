import unittest

import pandas as pd

from evaluation import inputs, replay, diagnostics, winner
from features import training_examples


class EvaluationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.X, cls.audit, cls.tables, cls.seed, cls.rows = inputs()

    def test_new_labels_are_released_before_use(self):
        issue = self.audit.loc["2026-W04", "issue"]
        train, labels = training_examples(self.X, self.audit, self.tables, issue)
        self.assertEqual(train.index[-1], "2026-W02")
        self.assertEqual(labels.iloc[-1], self.tables[issue].loc["2026-W02", "visit_mean"])

    def test_first_weeks_ignore_later_releases_and_unpublished_values(self):
        audit = self.audit.loc[:"2026-W04"]
        X = self.X.loc[audit.index]
        predictions = replay(X, audit, self.tables, self.seed)
        changed = {d: t.copy() for d, t in self.tables.items() if d <= audit.issue.max()}
        for day, table in changed.items():
            if day >= pd.Timestamp("2025-12-25"):
                unpublished = (day - pd.Timedelta(days=3)).strftime("%G-W%V")
                table.loc[unpublished, "visit_mean"] = 99999
        pd.testing.assert_frame_equal(predictions, replay(X, audit, changed, self.seed))
        self.assertTrue((predictions.calibration_end <= predictions.latest_required).all())
        self.assertTrue((predictions.calibration_n == 26).all())
        first = predictions.iloc[0]
        self.assertEqual(first.training_rows, 115)
        self.assertEqual(first.calibration_end, "2025-W50")

    def test_paired_replay_and_calendar_gaps(self):
        p = replay(self.X, self.audit, self.tables, self.seed)
        self.assertEqual(len(p), 96)
        self.assertNotIn("2026-W24", p.week.values)
        self.assertTrue(p.groupby("week").model.nunique().eq(2).all())
        scored, summary = diagnostics(p, self.rows)
        self.assertEqual(scored.actual.isna().sum(), 0)
        self.assertTrue(summary.lag1_pairs.eq(46).all())
        # 49 weeks give 47 two-week pairs. Two involve the missing W24.
        self.assertTrue(summary.lag2_pairs.eq(45).all())

    def test_tie_keeps_baseline(self):
        self.assertEqual(winner(25, 25), "mean_4")
        self.assertEqual(winner(24, 25), "ridge_extended_10")
