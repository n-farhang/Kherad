"""The RoB 1.0 comparison with a published accuracy: the interval resamples reviews, and the rule reads it."""
from __future__ import annotations

import unittest

from tests.support.evaluation_scripts import load

rob1 = load("medsr_rob1")


class Level(unittest.TestCase):
    def test_the_whole_interval_decides(self) -> None:
        self.assertEqual(rob1.level(0.71, 0.78, 0.701), "above")
        self.assertEqual(rob1.level(0.60, 0.69, 0.701), "below")
        self.assertEqual(rob1.level(0.66, 0.74, 0.701), "at its level")
        self.assertEqual(rob1.level(0.62, 0.72, 0.701), "not distinguishable")
        self.assertEqual(rob1.level(0.66, 0.76, 0.701), "not distinguishable")


class Interval(unittest.TestCase):
    def test_one_reviews_trials_are_drawn_together(self) -> None:
        # Two reviews, each agreeing with itself: a resample is all of one, all of the other, or both.
        trials = [{"review": 1, "accuracy": 1.0}] * 5 + [{"review": 2, "accuracy": 0.0}] * 5
        mean, low, high = rob1.interval(trials, lambda trial: trial["accuracy"], draws=400, seed=1)
        self.assertEqual((mean, low, high), (0.5, 0.0, 1.0))

    def test_trials_that_agree_everywhere_have_no_interval(self) -> None:
        trials = [{"review": number, "accuracy": 0.6} for number in range(8)]
        mean, low, high = rob1.interval(trials, lambda trial: trial["accuracy"], draws=200, seed=1)
        self.assertEqual((round(mean, 6), round(low, 6), round(high, 6)), (0.6, 0.6, 0.6))

    def test_the_seed_fixes_the_interval(self) -> None:
        trials = [{"review": number % 7, "accuracy": (number * 37 % 5) / 4} for number in range(40)]
        value = lambda trial: trial["accuracy"]  # noqa: E731
        self.assertEqual(rob1.interval(trials, value, draws=300), rob1.interval(trials, value, draws=300))


class Sets(unittest.TestCase):
    def test_the_unseen_and_the_scored_reviews_are_left_out_of_the_new_trials(self) -> None:
        self.assertLessEqual({20, 32, 36, 64, 78, 88, 76, 92, 79}, rob1.LEFT_OUT)
        self.assertIn("more", rob1.SETS)


if __name__ == "__main__":
    unittest.main()
