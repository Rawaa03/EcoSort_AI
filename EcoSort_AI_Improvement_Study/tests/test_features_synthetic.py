"""Synthetic in-memory tests for Improvement Study image descriptors."""

import unittest
from unittest.mock import patch

import numpy as np

from ecosort_improvement.features import color as color_module
from ecosort_improvement.features.color import extract_color_features
from ecosort_improvement.features.extractor import (
    extract_feature_set,
    feature_set_dimension,
    supported_feature_sets,
)
from ecosort_improvement.features.hog import extract_hog_features
from ecosort_improvement.features.lbp import extract_lbp_features


_HSV_RNG = np.random.default_rng(7)
_SYNTHETIC_HSV = _HSV_RNG.integers(0, 256, size=(96, 96, 3), dtype=np.uint8)
_SYNTHETIC_HSV[:, :, 0] %= 180


class SyntheticOpenCV:
    COLOR_RGB2HSV = 17

    @staticmethod
    def cvtColor(image: np.ndarray, conversion_code: int) -> np.ndarray:
        if conversion_code != SyntheticOpenCV.COLOR_RGB2HSV:
            raise AssertionError("unexpected color conversion code")
        if image.shape != (96, 96, 3) or image.dtype != np.uint8:
            raise AssertionError("unexpected synthetic image format")
        return _SYNTHETIC_HSV


class HandcraftedFeatureTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        rng = np.random.default_rng(42)
        cls.rgb_image = rng.integers(0, 256, size=(96, 96, 3), dtype=np.uint8)

    def test_lbp_and_hog_dimensions_dtype_and_finite_values(self) -> None:
        expected = (
            (extract_lbp_features(self.rgb_image), 10),
            (extract_hog_features(self.rgb_image), 4356),
        )
        for vector, dimension in expected:
            self.assertEqual(vector.shape, (dimension,))
            self.assertEqual(vector.dtype, np.float32)
            self.assertTrue(np.isfinite(vector).all())

    def test_color_dimension_dtype_and_finite_values(self) -> None:
        with patch.object(color_module, "cv2", SyntheticOpenCV):
            color = extract_color_features(self.rgb_image)
        self.assertEqual(color.shape, (60,))
        self.assertEqual(color.dtype, np.float32)
        self.assertTrue(np.isfinite(color).all())

    def test_color_histograms_are_normalized_in_rgb_hsv_order(self) -> None:
        with patch.object(color_module, "cv2", SyntheticOpenCV):
            color = extract_color_features(self.rgb_image)
        histogram_sums = color[:48].reshape(6, 8).sum(axis=1)
        np.testing.assert_allclose(histogram_sums, np.ones(6), atol=1e-6)

    def test_lbp_histogram_is_normalized(self) -> None:
        lbp = extract_lbp_features(self.rgb_image)
        self.assertAlmostEqual(float(lbp.sum()), 1.0, places=6)

    def test_feature_set_dimension_metadata(self) -> None:
        expected_dimensions = {
            "Color": 60,
            "LBP": 10,
            "HOG": 4356,
            "Color + LBP": 70,
            "Color + HOG": 4416,
            "LBP + HOG": 4366,
            "Color + LBP + HOG": 4426,
        }
        self.assertEqual(len(supported_feature_sets()), 7)
        for feature_set, dimension in expected_dimensions.items():
            self.assertEqual(feature_set_dimension(feature_set), dimension)

    def test_all_feature_sets_have_expected_dimensions(self) -> None:
        expected_dimensions = {
            "Color": 60,
            "LBP": 10,
            "HOG": 4356,
            "Color + LBP": 70,
            "Color + HOG": 4416,
            "LBP + HOG": 4366,
            "Color + LBP + HOG": 4426,
        }
        with patch.object(color_module, "cv2", SyntheticOpenCV):
            for feature_set, dimension in expected_dimensions.items():
                vector = extract_feature_set(self.rgb_image, feature_set)
                self.assertEqual(vector.shape, (dimension,))
                self.assertEqual(vector.dtype, np.float32)
                self.assertTrue(np.isfinite(vector).all())

    def test_combined_feature_order_is_color_then_lbp_then_hog(self) -> None:
        with patch.object(color_module, "cv2", SyntheticOpenCV):
            color = extract_color_features(self.rgb_image)
        lbp = extract_lbp_features(self.rgb_image)
        hog = extract_hog_features(self.rgb_image)
        with patch.object(color_module, "cv2", SyntheticOpenCV):
            combined = extract_feature_set(self.rgb_image, "Color + LBP + HOG")
        np.testing.assert_array_equal(combined, np.concatenate((color, lbp, hog)))

    def test_rejects_wrong_image_shape_and_dtype(self) -> None:
        with self.assertRaisesRegex(ValueError, "shape"):
            extract_feature_set(np.zeros((96, 96), dtype=np.uint8), "Color")
        with self.assertRaisesRegex(TypeError, "dtype uint8"):
            extract_feature_set(np.zeros((96, 96, 3), dtype=np.float32), "Color")

    def test_rejects_unsupported_feature_set(self) -> None:
        with self.assertRaisesRegex(ValueError, "Unsupported feature_set"):
            extract_feature_set(self.rgb_image, "Color + Geometry")

    def test_color_reports_missing_opencv_dependency(self) -> None:
        with patch.object(color_module, "cv2", None):
            with self.assertRaisesRegex(ImportError, "requires OpenCV"):
                extract_color_features(self.rgb_image)


if __name__ == "__main__":
    unittest.main()
