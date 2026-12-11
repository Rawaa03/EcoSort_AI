"""Synthetic configuration/factory tests; no model is fitted or evaluated."""

import unittest

from sklearn.ensemble import ExtraTreesClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

from ecosort_improvement.classical.configurations import (
    EXPERIMENT_CONFIGS,
    get_experiment_config,
)
from ecosort_improvement.classical.models import create_model


EXPECTED = {
    "E1": ("Color", 60, "rbf_svm"),
    "E2": ("Color", 60, "extra_trees"),
    "E3": ("Color + LBP", 70, "rbf_svm"),
    "E4": ("Color + LBP", 70, "extra_trees"),
    "E5": ("HOG", 4356, "rbf_svm"),
    "E6": ("Color + HOG", 4416, "rbf_svm"),
    "E7": ("Color + LBP + HOG", 4426, "rbf_svm"),
    "E8": ("LBP", 10, "rbf_svm"),
    "E9": ("LBP", 10, "extra_trees"),
    "E10": ("HOG", 4356, "extra_trees"),
    "E11": ("Color + HOG", 4416, "extra_trees"),
    "E12": ("Color + LBP + HOG", 4426, "extra_trees"),
}
SVM_PARAMETERS = {
    "kernel": "rbf",
    "C": 10,
    "gamma": "scale",
    "class_weight": "balanced",
}
EXTRA_TREES_PARAMETERS = {
    "n_estimators": 500,
    "max_features": "sqrt",
    "class_weight": "balanced",
    "random_state": 42,
    "n_jobs": -1,
}


class ClassicalConfigurationTests(unittest.TestCase):
    def test_all_twelve_experiment_configurations_exist(self) -> None:
        self.assertEqual(set(EXPERIMENT_CONFIGS), set(EXPECTED))

    def test_feature_combinations_dimensions_and_classifier_types(self) -> None:
        for experiment_id, (features, dimension, classifier_type) in EXPECTED.items():
            with self.subTest(experiment_id=experiment_id):
                config = get_experiment_config(experiment_id)
                self.assertEqual(config.feature_combination, features)
                self.assertEqual(config.expected_feature_dimension, dimension)
                self.assertEqual(config.classifier_type, classifier_type)

    def test_svm_constructor_parameters_and_scaling(self) -> None:
        for experiment_id in ("E1", "E3", "E5", "E6", "E7", "E8"):
            with self.subTest(experiment_id=experiment_id):
                config = get_experiment_config(experiment_id)
                expected_parameters = dict(SVM_PARAMETERS)
                if experiment_id == "E5":
                    expected_parameters["random_state"] = 42
                self.assertEqual(dict(config.classifier_parameters), expected_parameters)
                self.assertEqual(config.preprocessing_requirements, ("StandardScaler()",))

                model = create_model(experiment_id)
                self.assertIsInstance(model, Pipeline)
                scaler_name, classifier_name = config.pipeline_step_names
                self.assertIsInstance(model.named_steps[scaler_name], StandardScaler)
                classifier = model.named_steps[classifier_name]
                self.assertIsInstance(classifier, SVC)
                for name, value in expected_parameters.items():
                    self.assertEqual(classifier.get_params(deep=False)[name], value)
                self.assertFalse(hasattr(classifier, "support_"))

    def test_extra_trees_parameters_and_no_scaling(self) -> None:
        for experiment_id in ("E2", "E4", "E9", "E10", "E11", "E12"):
            with self.subTest(experiment_id=experiment_id):
                config = get_experiment_config(experiment_id)
                self.assertEqual(
                    dict(config.classifier_parameters), EXTRA_TREES_PARAMETERS
                )
                self.assertEqual(config.preprocessing_requirements, ())

                model = create_model(experiment_id)
                self.assertIsInstance(model, ExtraTreesClassifier)
                for name, value in EXTRA_TREES_PARAMETERS.items():
                    self.assertEqual(model.get_params(deep=False)[name], value)
                self.assertFalse(hasattr(model, "estimators_"))

    def test_invalid_experiment_ids_are_rejected(self) -> None:
        for experiment_id in ("E0", "E13", "", "not-an-experiment"):
            with self.subTest(experiment_id=experiment_id):
                with self.assertRaisesRegex(ValueError, "Unknown experiment ID"):
                    get_experiment_config(experiment_id)

    def test_configuration_parameters_are_immutable(self) -> None:
        config = get_experiment_config("E1")
        with self.assertRaises(TypeError):
            config.classifier_parameters["C"] = 99  # type: ignore[index]


if __name__ == "__main__":
    unittest.main()
