import unittest

from evaluate import summarize


class MetricsTest(unittest.TestCase):
    def test_archived_heatmap(self):
        result = summarize(225, 0, 10, 0)
        self.assertAlmostEqual(result["accuracy"], 0.9574468085106383)
        self.assertEqual(result["accuracy"], result["majority_baseline"])
        self.assertEqual(result["balanced_accuracy"], 0.5)
        self.assertIsNone(result["class_1_precision"])
        self.assertEqual(result["class_1_recall"], 0)
        self.assertEqual(result["class_1_f1"], 0)

    def test_asymmetric_errors(self):
        result = summarize(8, 2, 1, 3)
        self.assertEqual(result["class_1_precision"], 3 / 5)
        self.assertEqual(result["class_1_recall"], 3 / 4)
        self.assertEqual(result["class_1_f1"], 2 / 3)
        self.assertEqual(result["balanced_accuracy"], 0.775)

    def test_perfect(self):
        self.assertEqual(summarize(3, 0, 0, 2)["balanced_accuracy"], 1)

    def test_invalid_input(self):
        for values in [(1, 0, 0, 0), (0, 0, 1, 1), (-1, 2, 1, 0)]:
            with self.assertRaises(ValueError):
                summarize(*values)
