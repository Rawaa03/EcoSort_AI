"""Tests for Phase 3 loading, split, and metrics without fitting classifiers."""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

import numpy as np

from src.experiments.data import load_feature_dataset
from src.experiments.metrics import calculate_metrics
from src.experiments.split import make_split, save_split


class ExperimentDataTests(unittest.TestCase):
    def test_real_feature_artifact_loads_and_validates(self) -> None:
        root = Path(__file__).resolve().parents[1]
        dataset = load_feature_dataset(root / "data/processed/feature_matrices.npz",
                                       root / "data/processed/feature_manifest.json")
        self.assertEqual(len(dataset.labels), 4752)
        self.assertEqual(dataset.matrices["combined"].shape, (4752, 4426))

    def test_non_finite_matrix_is_rejected(self) -> None:
        with tempfile.TemporaryDirectory(dir=Path(__file__).resolve().parents[1]) as folder:
            root = Path(folder)
            np.savez(root / "features.npz", X_color=np.array([[np.nan]]), X_lbp=np.ones((1, 1)),
                     X_hog=np.ones((1, 1)), X_combined=np.ones((1, 1)), y=np.array(["A"]),
                     image_paths=np.array(["a.jpg"]))
            manifest = {"classes": ["A"], "feature_sets": {name: {"shape": [1, 1]} for name in
                        ("color", "lbp", "hog", "combined")}}
            (root / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "NaN"):
                load_feature_dataset(root / "features.npz", root / "manifest.json")

    def test_split_is_reproducible_stratified_and_disjoint(self) -> None:
        labels = np.repeat(["A", "B", "C"], [30, 20, 10])
        first, second = make_split(labels), make_split(labels)
        np.testing.assert_array_equal(first[0], second[0])
        np.testing.assert_array_equal(first[1], second[1])
        self.assertFalse(set(first[0]) & set(first[1]))
        self.assertEqual(len(first[1]), 12)
        for label in np.unique(labels):
            self.assertAlmostEqual(np.mean(labels[first[1]] == label), np.mean(labels == label), delta=0.04)

    def test_saved_split_does_not_overwrite(self) -> None:
        with tempfile.TemporaryDirectory(dir=Path(__file__).resolve().parents[1]) as folder:
            train, test = make_split(np.repeat(["A", "B"], 10))
            save_split(train, test, Path(folder), 20)
            with self.assertRaises(FileExistsError):
                save_split(train, test, Path(folder), 20)

    def test_metric_calculation(self) -> None:
        values = calculate_metrics(["A", "A", "B", "B"], ["A", "B", "B", "B"])
        self.assertEqual(values["accuracy"], 0.75)
        self.assertAlmostEqual(values["macro_precision"], 5 / 6)
        self.assertAlmostEqual(values["macro_recall"], 0.75)
        self.assertAlmostEqual(values["macro_f1"], 11 / 15)
        self.assertAlmostEqual(values["weighted_f1"], 11 / 15)


if __name__ == "__main__":
    unittest.main()
