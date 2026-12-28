"""Check pooling, F1 averaging, and the checkpoint definition of convergence."""

import unittest
from math import sqrt

from utils.metrics import ClassificationMetrics, summarize


class ClassificationTests(unittest.TestCase):
    def test_unequal_batches_and_missing_class(self):
        metrics = ClassificationMetrics(4)
        metrics.update([0, 0], [0, 1], 0.5)
        metrics.update([0, 1, 2, 2], [1, 1, 1, 2], 4.0)
        result = metrics.compute()
        self.assertEqual(result["samples"], 6)
        self.assertEqual(result["loss"], 0.75)
        self.assertEqual(result["accuracy"], 0.5)
        self.assertEqual(result["micro_f1"], 0.5)
        self.assertAlmostEqual(result["macro_f1"], (1 / 2 + 2 / 5 + 2 / 3 + 0) / 4)
        self.assertAlmostEqual(result["weighted_f1"], (3 / 2 + 2 / 5 + 4 / 3) / 6)

    def test_absent_predictions_and_absent_targets(self):
        metrics = ClassificationMetrics(3)
        metrics.update([0, 0], [1, 1], 3.0)
        self.assertEqual(metrics.compute()["macro_f1"], 0.0)
        metrics.update([2], [2], 0.0)
        self.assertAlmostEqual(metrics.compute()["macro_f1"], 1 / 3)
        self.assertAlmostEqual(metrics.compute()["weighted_f1"], 1 / 3)

    def test_bad_batches_leave_counts_unchanged(self):
        metrics = ClassificationMetrics(2)
        with self.assertRaises(ValueError):
            metrics.compute()
        metrics.update([1], [1], 0.1)
        original = metrics.compute()
        for args in [([0], [], 0), ([0, 1], [0, 2], 0), ([-1], [0], 0), ([0], [0], float("nan"))]:
            with self.assertRaises(ValueError):
                metrics.update(*args)
            self.assertEqual(metrics.compute(), original)


class SummaryTests(unittest.TestCase):
    def test_last_rounds_and_observed_checkpoints_are_separate(self):
        history = [
            {"round": 20, "accuracy": 0.1, "checkpoint_loss": 1.0},
            {"round": 40, "accuracy": 0.2, "checkpoint_loss": 0.9},
            {"round": 58, "accuracy": 0.6, "checkpoint_loss": None},
            {"round": 59, "accuracy": 0.7, "checkpoint_loss": None},
            {"round": 60, "accuracy": 0.8, "checkpoint_loss": 0.7},
        ]
        result = summarize(history, 1.0)
        self.assertAlmostEqual(result["mean_top1_last_3"], 0.7)
        self.assertAlmostEqual(result["std_top1_last_3"], sqrt(0.02 / 3))
        self.assertEqual(result["first_loss_below"], 40)
        self.assertIsNone(summarize(history, 0.7)["first_loss_below"])

    def test_short_history_does_not_extrapolate(self):
        result = summarize([{"round": 1, "accuracy": 0.9, "checkpoint_loss": 0}], 1.0)
        self.assertIsNone(result["mean_top1_last_3"])
        self.assertIsNone(result["std_top1_last_3"])
        self.assertEqual(result["first_loss_below"], 1)
        self.assertTrue(all(x is None for x in summarize([], 1.0).values()))


if __name__ == "__main__":
    unittest.main()
