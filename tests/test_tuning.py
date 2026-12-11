"""Fast Phase 4 tuning utility tests; do not run RealWaste fits here."""

from __future__ import annotations

import unittest
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd

from src.experiments.tuning import OMITTED_CANDIDATES, make_shared_folds, split_training_partition
from src.experiments.tuning_config import (
    candidate_budget, sampled_candidates, search_groups,
)
from src.experiments.tuning_reporting import write_phase4_reports
from src.models.classifiers import build_baseline


class TuningConfigurationTests(unittest.TestCase):
    def test_candidate_count_and_group_shortlist(self) -> None:
        groups = search_groups()
        self.assertEqual(len(groups), 11)
        self.assertEqual(candidate_budget(), 56)
        self.assertNotIn(("RBF SVM", "hog"), {(group.model, group.feature_set) for group in groups})
        self.assertNotIn(("RBF SVM", "combined"), {(group.model, group.feature_set) for group in groups})

    def test_random_candidates_are_reproducible_unique_and_valid(self) -> None:
        for group in search_groups():
            first = sampled_candidates(group)
            second = sampled_candidates(group)
            self.assertEqual(first, second)
            self.assertEqual(len(first), group.candidate_count)
            self.assertEqual(len({tuple(sorted(candidate.items())) for candidate in first}), len(first))
            for candidate in first:
                pipeline = build_baseline(group.model)
                if group.model == "KNN":
                    pipeline.set_params(classifier__n_jobs=1)
                pipeline.set_params(**candidate)

    def test_documented_omission_matches_the_sampled_high_cost_setting(self) -> None:
        group = next(item for item in search_groups() if item.key == "random_forest__combined")
        candidate = sampled_candidates(group)[3]
        self.assertEqual(candidate["classifier__max_features"], 0.5)
        self.assertEqual(candidate["classifier__n_estimators"], 150)
        self.assertIn((group.key, "random_004"), OMITTED_CANDIDATES)


class TuningSplitTests(unittest.TestCase):
    def setUp(self) -> None:
        self.labels = np.repeat(np.array([f"class_{i}" for i in range(9)]), 30)
        self.indices = np.arange(len(self.labels)) + 1000
        self.X = np.arange(len(self.labels) * 3, dtype=np.float32).reshape(len(self.labels), 3)

    def test_internal_split_is_reproducible_and_disjoint(self) -> None:
        first = split_training_partition(self.X, self.labels, self.indices)
        second = split_training_partition(self.X, self.labels, self.indices)
        np.testing.assert_array_equal(first[4], second[4])
        np.testing.assert_array_equal(first[5], second[5])
        self.assertFalse(set(first[4]) & set(first[5]))
        self.assertEqual(len(first[4]) + len(first[5]), len(self.indices))
        self.assertTrue(np.isin(np.concatenate((first[4], first[5])), self.indices).all())

    def test_shared_folds_are_repeatable_and_cover_development_rows(self) -> None:
        _, y_dev, _, _, _, _ = split_training_partition(self.X, self.labels, self.indices)
        first, second = make_shared_folds(y_dev), make_shared_folds(y_dev)
        self.assertEqual(len(first), 3)
        for (train_a, valid_a), (train_b, valid_b) in zip(first, second):
            np.testing.assert_array_equal(train_a, train_b)
            np.testing.assert_array_equal(valid_a, valid_b)
            self.assertFalse(set(train_a) & set(valid_a))


class TuningReportingTests(unittest.TestCase):
    def test_report_writer_keeps_phase4_outputs_in_requested_directory(self) -> None:
        root = Path(__file__).resolve().parents[1]
        checkpoint = pd.DataFrame([
            {"group_key": "logistic_regression__color", "candidate_id": "baseline",
             "candidate_role": "Phase 3 default", "model": "Logistic Regression", "feature_set": "color",
             "params_json": "{}", "macro_f1_mean": 0.5, "macro_f1_std": 0.01, "fit_time_mean_s": 0.2},
            {"group_key": "logistic_regression__color", "candidate_id": "random_001",
             "candidate_role": "random_search", "model": "Logistic Regression", "feature_set": "color",
             "params_json": "{\"classifier__C\":10.0}", "macro_f1_mean": 0.6,
             "macro_f1_std": 0.01, "fit_time_mean_s": 0.2},
        ])
        selections = pd.DataFrame([{
            "group_key": "logistic_regression__color", "model": "Logistic Regression", "feature_set": "color",
            "candidate_id": "random_001", "params_json": "{\"classifier__C\":10.0}",
            "cv_macro_f1_mean": 0.6, "cv_macro_f1_std": 0.01, "selection_macro_f1": 0.58,
        }])
        with tempfile.TemporaryDirectory(dir=root) as temporary:
            results_dir = Path(temporary) / "results"
            reports_dir = Path(temporary) / "reports"
            write_phase4_reports(checkpoint, selections, results_dir, reports_dir)
            self.assertTrue((results_dir / "tuning_results.csv").exists())
            self.assertTrue((results_dir / "default_references.csv").exists())
            self.assertTrue((reports_dir / "phase4_tuning_report.md").exists())


if __name__ == "__main__":
    unittest.main()
