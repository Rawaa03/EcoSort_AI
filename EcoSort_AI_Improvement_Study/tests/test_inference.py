"""Synthetic inference utility tests; no real images or model files are used."""

import builtins
import importlib
import unittest
from unittest import mock

import numpy as np

from ecosort_improvement.inference.common import CLASS_NAMES
from ecosort_improvement.inference import classical, deep_learning
from ecosort_improvement.features import color as color_features
from ecosort_improvement.features.color import extract_color_features
from ecosort_improvement.features.extractor import extract_feature_set
from ecosort_improvement.features.lbp import extract_lbp_features


class InferenceModuleTests(unittest.TestCase):
    def test_class_order_matches_verified_configuration(self) -> None:
        self.assertEqual(
            CLASS_NAMES,
            (
                "Cardboard", "Food Organics", "Glass", "Metal",
                "Miscellaneous Trash", "Paper", "Plastic", "Textile Trash",
                "Vegetation",
            ),
        )

    def test_e3_synthetic_feature_dimension_and_order(self) -> None:
        rgb = np.zeros((48, 64, 3), dtype=np.uint8)
        expected = np.concatenate(
            (np.full(60, 1.0, dtype=np.float32), np.full(10, 2.0, dtype=np.float32))
        )
        with mock.patch(
            "ecosort_improvement.features.extractor.extract_feature_set",
            return_value=expected,
        ) as extractor:
            vector = classical.extract_e3_features_from_rgb(rgb)
        extractor.assert_called_once()
        self.assertEqual(extractor.call_args.args[1], "Color + LBP")
        self.assertEqual(vector.shape, (70,))
        self.assertEqual(vector.dtype, np.float32)
        np.testing.assert_array_equal(vector[:60], np.ones(60, dtype=np.float32))
        np.testing.assert_array_equal(vector[60:], np.full(10, 2.0, dtype=np.float32))

    @unittest.skipUnless(color_features.cv2 is not None, "OpenCV is not installed")
    def test_e3_actual_descriptors_keep_color_then_lbp_order(self) -> None:
        rgb = np.random.default_rng(7).integers(
            0, 256, size=(40, 52, 3), dtype=np.uint8
        )
        resized = classical.prepare_e3_rgb_image(rgb)
        color = extract_color_features(resized)
        lbp = extract_lbp_features(resized)
        expected = np.concatenate((color, lbp))
        actual = extract_feature_set(resized, "Color + LBP")
        self.assertEqual(actual.shape, (70,))
        self.assertEqual(actual.dtype, np.float32)
        np.testing.assert_array_equal(actual[:60], color)
        np.testing.assert_array_equal(actual[60:], lbp)
        inference_vector = classical.extract_e3_features_from_rgb(rgb)
        np.testing.assert_array_equal(inference_vector, expected)

    def test_missing_opencv_dependency_is_clear(self) -> None:
        if color_features.cv2 is not None:
            self.skipTest("OpenCV is available in this environment")
        with self.assertRaisesRegex(ImportError, "requires OpenCV"):
            extract_color_features(np.zeros((96, 96, 3), dtype=np.uint8))

    def test_classical_input_validation(self) -> None:
        with self.assertRaises(ValueError):
            classical.prepare_e3_rgb_image(np.zeros((20, 20), dtype=np.uint8))
        with self.assertRaises(TypeError):
            classical.prepare_e3_rgb_image(np.zeros((20, 20, 3), dtype=np.float32))
        with self.assertRaises(TypeError):
            classical.load_e3_predictor(None)

    def test_classical_predictor_preserves_class_labels(self) -> None:
        class FakeEstimator:
            def predict(self, features):
                self.seen = features
                return np.asarray(["Plastic"])

        predictor = classical.LoadedE3Predictor(FakeEstimator(), CLASS_NAMES)
        result = classical.predict_e3_features(
            predictor, np.zeros(70, dtype=np.float32)
        )
        self.assertEqual(result.label, "Plastic")
        self.assertEqual(result.class_order, CLASS_NAMES)
        self.assertIsNone(result.scores)

    def test_dl_input_validation_and_unknown_architecture(self) -> None:
        with self.assertRaises(ValueError):
            deep_learning.canonical_architecture("VGG19")
        with self.assertRaises(ValueError):
            deep_learning.preprocess_deep_learning_rgb(
                np.zeros((10, 10), dtype=np.uint8), "MobileNetV3Large"
            )
        with self.assertRaises(TypeError):
            deep_learning.preprocess_deep_learning_rgb(
                np.zeros((10, 10, 3), dtype=np.float32), "MobileNetV3Large"
            )

    def test_efficientnet_preprocessing_must_be_explicit(self) -> None:
        rgb = np.zeros((20, 20, 3), dtype=np.uint8)
        with self.assertRaisesRegex(ValueError, "include_preprocessing is unresolved"):
            deep_learning.preprocess_deep_learning_rgb(rgb, "EfficientNetB0")
        with self.assertRaisesRegex(ValueError, "external_preprocessor is required"):
            deep_learning.preprocess_deep_learning_rgb(
                rgb, "EfficientNetB0", efficientnet_include_preprocessing=False
            )
        with self.assertRaisesRegex(TypeError, "checkpoint_path"):
            deep_learning.load_deep_learning_predictor(
                None, "EfficientNetB0", efficientnet_include_preprocessing=True
            )

    def test_dl_class_order_decoding(self) -> None:
        probabilities = np.zeros(9, dtype=np.float32)
        probabilities[6] = 0.9
        result = deep_learning.decode_class_probabilities(probabilities)
        self.assertEqual(result.label, "Plastic")
        self.assertEqual(result.class_order, CLASS_NAMES)
        self.assertAlmostEqual(result.scores[6], 0.9, places=6)
        with self.assertRaises(ValueError):
            deep_learning.decode_class_probabilities(probabilities, tuple(reversed(CLASS_NAMES)))

    def test_import_does_not_load_joblib_model_or_tensorflow(self) -> None:
        original_import = builtins.__import__
        import joblib

        def reject_optional_runtime(name, *args, **kwargs):
            if name in {"tensorflow", "joblib"}:
                raise AssertionError(f"Optional import attempted: {name}")
            return original_import(name, *args, **kwargs)

        with mock.patch("builtins.__import__", side_effect=reject_optional_runtime):
            with mock.patch.object(joblib, "load") as model_load:
                importlib.reload(classical)
                model_load.assert_not_called()
            importlib.reload(classical)
            importlib.reload(deep_learning)

    def test_missing_joblib_dependency_is_clear(self) -> None:
        original_import = builtins.__import__

        def reject_joblib(name, *args, **kwargs):
            if name == "joblib":
                raise ModuleNotFoundError("synthetic missing joblib")
            return original_import(name, *args, **kwargs)

        with mock.patch("builtins.__import__", side_effect=reject_joblib):
            with self.assertRaisesRegex(ImportError, "requires joblib"):
                classical.load_e3_predictor("caller-supplied.joblib")

    def test_missing_tensorflow_dependency_is_clear(self) -> None:
        original_import = builtins.__import__

        def reject_tensorflow(name, *args, **kwargs):
            if name == "tensorflow":
                raise ModuleNotFoundError("synthetic missing TensorFlow")
            return original_import(name, *args, **kwargs)

        with mock.patch("builtins.__import__", side_effect=reject_tensorflow):
            with self.assertRaisesRegex(ImportError, "requires TensorFlow"):
                deep_learning._require_tensorflow()


if __name__ == "__main__":
    unittest.main()
