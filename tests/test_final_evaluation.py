"""Synthetic tests for final evaluation utilities; never evaluate RealWaste test rows."""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

import numpy as np

from src.experiments.final_evaluation import (
    calculate_test_metrics,
    protected_artifact_paths,
    snapshot_protected_artifacts,
    validate_saved_split,
)


class FinalEvaluationMetricTests(unittest.TestCase):
    def test_metrics_and_confusion_matrices_use_fixed_class_order(self) -> None:
        classes = ("A", "B", "C")
        true = np.array(["A", "A", "B", "B", "C", "C"])
        pred = np.array(["A", "B", "B", "B", "A", "C"])
        metrics, per_class, raw, normalized = calculate_test_metrics(true, pred, classes)
        self.assertAlmostEqual(metrics["accuracy"], 4 / 6)
        self.assertAlmostEqual(metrics["macro_precision"], (1 / 2 + 2 / 3 + 1) / 3)
        self.assertAlmostEqual(metrics["macro_recall"], (1 / 2 + 1 + 1 / 2) / 3)
        self.assertAlmostEqual(metrics["macro_f1"], (1 / 2 + 4 / 5 + 2 / 3) / 3)
        self.assertEqual(per_class["class"].tolist(), list(classes))
        np.testing.assert_array_equal(raw, np.array([[1, 1, 0], [0, 2, 0], [1, 0, 1]]))
        np.testing.assert_allclose(normalized.sum(axis=1), np.ones(3))

    def test_invalid_labels_and_misaligned_predictions_are_rejected(self) -> None:
        with self.assertRaises(ValueError):
            calculate_test_metrics(np.array(["A"]), np.array(["B", "B"]), ("A", "B"))
        with self.assertRaises(ValueError):
            calculate_test_metrics(np.array(["A"]), np.array(["unknown"]), ("A", "B"))


class FinalEvaluationSplitTests(unittest.TestCase):
    def test_saved_split_validation_checks_partition_integrity(self) -> None:
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            split = root / "split.npz"
            metadata = root / "metadata.json"
            train = np.arange(8)
            test = np.arange(8, 10)
            np.savez(split, train_idx=train, test_idx=test)
            metadata.write_text(json.dumps({"seed": 42, "test_size": 0.2, "n_samples": 10,
                                            "train_count": 8, "test_count": 2}), encoding="utf-8")
            actual_train, actual_test, hashes = validate_saved_split(
                split, metadata, expected_train_count=8, expected_test_count=2, expected_n_samples=10
            )
            np.testing.assert_array_equal(actual_train, train)
            np.testing.assert_array_equal(actual_test, test)
            self.assertEqual(len(hashes["split_sha256"]), 64)

    def test_overlapping_split_is_rejected(self) -> None:
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            np.savez(root / "split.npz", train_idx=np.array([0, 1, 2, 3]),
                     test_idx=np.array([3, 4]))
            (root / "metadata.json").write_text(json.dumps({"seed": 42, "test_size": 0.2,
                "n_samples": 6, "train_count": 4, "test_count": 2}), encoding="utf-8")
            with self.assertRaises(ValueError):
                validate_saved_split(root / "split.npz", root / "metadata.json",
                                     expected_train_count=4, expected_test_count=2,
                                     expected_n_samples=6)


class FinalEvaluationPreservationTests(unittest.TestCase):
    def test_phase_artifact_enumeration_includes_phase4_durable_files(self) -> None:
        paths = protected_artifact_paths()
        relative = {path.relative_to(Path(__file__).resolve().parents[1]).as_posix() for path in paths}
        self.assertIn("results/phase4/best_tuned_pipeline.joblib", relative)
        self.assertIn("reports/phase4/phase4_tuning_report.md", relative)

    def test_snapshot_records_hashes_in_requested_d_directory(self) -> None:
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            (root / "data/processed").mkdir(parents=True)
            (root / "data/processed/matrix.bin").write_bytes(b"matrix")
            (root / "reports").mkdir()
            (root / "reports/feature_diagnostics.png").write_bytes(b"figure")
            output = root / "results/phase5/hashes.json"
            output.parent.mkdir(parents=True)
            snapshot = snapshot_protected_artifacts(output, root)
            self.assertEqual(snapshot["file_count"], 2)
            self.assertTrue(output.exists())


if __name__ == "__main__":
    unittest.main()
