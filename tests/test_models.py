"""Small examples with answers we can calculate by hand."""

import unittest

import pandas as pd


class ModelTests(unittest.TestCase):
    def test_errors_in_visits(self):
        from metrics import score
        result = score([700, 750, 800], [710, 730, 830])
        self.assertEqual(result["mae"], 20)
        self.assertAlmostEqual(result["rmse"], (1400 / 3) ** 0.5)
        self.assertAlmostEqual(result["bias"], 20 / 3)

    def test_incomplete_predictions_are_rejected(self):
        from metrics import score
        for predictions in [[1], [1, float("nan")]]:
            with self.assertRaises(ValueError):
                score([1, 2], predictions)

    def test_baselines(self):
        from models import baselines
        row = pd.Series(dict(visits_lag_2=710, rolling_mean_4=700, visits_lag_52=660))
        self.assertEqual(baselines(row), {"latest": 710, "mean_4": 700, "seasonal": 660})

    def test_line_and_ridge(self):
        from models import regression
        X = pd.DataFrame({"visits": [100, 200, 300]})
        y = [120, 190, 320]
        future = pd.DataFrame({"visits": [400]})
        self.assertAlmostEqual(regression().fit(X, y).predict(future)[0], 410)
        # After standardization the sum of squares is 3. Alpha 3 halves the slope.
        self.assertAlmostEqual(regression(3).fit(X, y).predict(future)[0], 310)
