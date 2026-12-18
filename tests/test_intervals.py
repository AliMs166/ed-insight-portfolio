import unittest

from intervals import margin, interval_score


class IntervalTests(unittest.TestCase):
    def test_rank_22_of_26(self):
        self.assertEqual(margin(range(-26, 0)), 22)
        self.assertEqual(margin([5, 10, 12, 15, 18, 20, 25, 30, 40, 60]), 40)

    def test_unusable_errors(self):
        for errors in [[], [1, 2], [1, 2, 3, 4, float("nan")]]:
            with self.assertRaises(ValueError):
                margin(errors)

    def test_boundaries_and_misses(self):
        for y in [700, 750, 800]:
            self.assertEqual(interval_score(y, 700, 800), 100)
        for y in [680, 820]:
            self.assertEqual(interval_score(y, 700, 800), 300)
