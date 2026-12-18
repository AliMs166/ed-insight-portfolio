"""Rebuild both stages offline and verify predictions against the published table."""
import unittest

import pandas as pd

import evaluation
import validation


def main():
    validation.main()
    evaluation.main()
    expected = pd.read_csv(evaluation.ROOT / "docs" / "forecasts.csv")
    actual = pd.read_csv(evaluation.OUTPUT / "forecasts.csv")
    pd.testing.assert_frame_equal(actual, expected, rtol=1e-8, atol=1e-8)
    print("All forecast rows match the reference table.")
    suite = unittest.defaultTestLoader.discover(str(evaluation.ROOT / "tests"))
    if not unittest.TextTestRunner().run(suite).wasSuccessful():
        raise SystemExit(1)


if __name__ == "__main__":
    main()
