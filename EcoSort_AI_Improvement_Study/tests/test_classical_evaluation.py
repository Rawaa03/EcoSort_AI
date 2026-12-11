"""Synthetic metric tests with hand-calculated expected outcomes."""

import json
import unittest

import numpy as np

from ecosort_improvement.classical.evaluation import calculate_metrics


class ClassificationEvaluationTests(unittest.TestCase):
    def setUp(self) -> None:
        # Deliberately non-alphabetical to verify that the supplied order wins.
        self.class_order = ("B", "A", "C")
        self.y_true = np.array(["A", "A", "A", "B", "C", "C"])
        self.y_pred = np.array(["A", "B", "A", "C", "C", "C"])

    def test_metrics_match_manual_calculations(self) -> None:
        result = calculate_metrics(self.y_true, self.y_pred, self.class_order)

        self.assertAlmostEqual(result["accuracy"], 2 / 3)
        self.assertAlmostEqual(result["macro_precision"], 5 / 9)
        self.assertAlmostEqual(result["macro_recall"], 5 / 9)
        self.assertAlmostEqual(result["macro_f1"], 8 / 15)
        self.assertAlmostEqual(result["weighted_precision"], 13 / 18)
        self.assertAlmostEqual(result["weighted_recall"], 2 / 3)
        self.assertAlmostEqual(result["weighted_f1"], 2 / 3)
        self.assertEqual(result["n_samples"], 6)

    def test_class_order_per_class_metrics_and_confusion_matrix(self) -> None:
        result = calculate_metrics(self.y_true, self.y_pred, self.class_order)

        self.assertEqual(result["class_order"], ["B", "A", "C"])
        self.assertEqual(list(result["per_class"]), ["B", "A", "C"])
        self.assertEqual(
            result["confusion_matrix"],
            [
                [0, 0, 1],
                [1, 2, 0],
                [0, 0, 2],
            ],
        )
        self.assertEqual(result["per_class"]["A"]["support"], 3)
        self.assertAlmostEqual(result["per_class"]["A"]["precision"], 1.0)
        self.assertAlmostEqual(result["per_class"]["A"]["recall"], 2 / 3)
        self.assertAlmostEqual(result["per_class"]["A"]["f1"], 0.8)

    def test_classification_report_has_per_class_and_average_sections(self) -> None:
        result = calculate_metrics(self.y_true, self.y_pred, self.class_order)
        report = result["classification_report"]

        self.assertEqual(list(report)[:3], ["B", "A", "C"])
        self.assertIn("accuracy", report)
        self.assertIn("macro avg", report)
        self.assertIn("weighted avg", report)
        self.assertAlmostEqual(report["macro avg"]["f1-score"], 8 / 15)

    def test_result_is_json_serializable(self) -> None:
        result = calculate_metrics(self.y_true, self.y_pred, self.class_order)
        encoded = json.dumps(result)
        self.assertIsInstance(encoded, str)

    def test_rejects_empty_inputs(self) -> None:
        with self.assertRaisesRegex(ValueError, "must not be empty"):
            calculate_metrics([], [], self.class_order)

    def test_rejects_unequal_lengths(self) -> None:
        with self.assertRaisesRegex(ValueError, "lengths differ"):
            calculate_metrics(["A", "B"], ["A"], self.class_order)

    def test_rejects_non_one_dimensional_inputs(self) -> None:
        with self.assertRaisesRegex(ValueError, "one-dimensional"):
            calculate_metrics([["A"]], [["A"]], self.class_order)

    def test_rejects_labels_missing_from_class_order(self) -> None:
        with self.assertRaisesRegex(ValueError, "missing from class_order"):
            calculate_metrics(["A", "Z"], ["A", "A"], self.class_order)

    def test_rejects_duplicate_class_order(self) -> None:
        with self.assertRaisesRegex(ValueError, "duplicate class names"):
            calculate_metrics(self.y_true, self.y_pred, ("A", "A", "B"))


if __name__ == "__main__":
    unittest.main()
