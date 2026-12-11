"""Basic unit tests for preprocessing and handcrafted feature vectors."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

import numpy as np
from PIL import Image

from src.features import extract_feature_set, preprocess_image
from src.features.color import COLOR_HISTOGRAM_BINS, color_feature_names
from src.features.hog import hog_feature_names
from src.features.texture import lbp_feature_names
from src.features.preprocessing import ImagePreprocessingError


class FeatureExtractionTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        # Non-square, non-gray synthetic image to exercise conversion and resizing.
        cls.source_image = Image.new("RGB", (120, 80), color=(170, 90, 35))
        for x in range(40, 80):
            for y in range(20, 60):
                cls.source_image.putpixel((x, y), (30, 180, 220))
        cls.prepared = preprocess_image(cls.source_image)

    def test_preprocessing_shapes_and_ranges(self) -> None:
        image = self.prepared
        self.assertEqual(image.rgb.shape, (96, 96, 3))
        self.assertEqual(image.rgb.dtype, np.uint8)
        self.assertEqual(image.gray_uint8.shape, (96, 96))
        self.assertTrue(np.isfinite(image.rgb_float).all())
        self.assertTrue(np.isfinite(image.hsv).all())
        self.assertTrue(np.isfinite(image.gray).all())
        self.assertGreaterEqual(float(image.rgb_float.min()), 0.0)
        self.assertLessEqual(float(image.rgb_float.max()), 1.0)

    def test_exif_orientation_is_applied_before_resize(self) -> None:
        oriented = Image.new("RGB", (40, 20), color=(0, 0, 220))
        for x in range(20):
            for y in range(20):
                oriented.putpixel((x, y), (220, 0, 0))
        exif = Image.Exif()
        exif[274] = 6  # Rotate 90 degrees clockwise when displayed.
        with tempfile.TemporaryDirectory(dir=Path(__file__).resolve().parents[1]) as temporary_directory:
            path = Path(temporary_directory) / "orientation.jpg"
            oriented.save(path, exif=exif)
            prepared = preprocess_image(path)
        top_band = prepared.rgb[:20].mean(axis=(0, 1))
        left_band = prepared.rgb[:, :20].mean(axis=(0, 1))
        self.assertGreater(float(top_band[0]), float(left_band[0]))

    def test_color_histogram_dimensions_and_normalization(self) -> None:
        vector, names = extract_feature_set(self.prepared, "color")
        self.assertEqual(vector.size, 60)
        self.assertEqual(len(names), len(color_feature_names()))
        for start in range(0, COLOR_HISTOGRAM_BINS * 6, COLOR_HISTOGRAM_BINS):
            self.assertAlmostEqual(float(vector[start:start + COLOR_HISTOGRAM_BINS].sum()), 1.0, places=5)
        self.assertTrue(np.isfinite(vector).all())

    def test_lbp_dimension_and_normalization(self) -> None:
        vector, names = extract_feature_set(self.prepared, "lbp")
        self.assertEqual(vector.size, 10)
        self.assertEqual(len(names), len(lbp_feature_names()))
        self.assertAlmostEqual(float(vector.sum()), 1.0, places=5)
        self.assertTrue(np.isfinite(vector).all())

    def test_hog_dimension(self) -> None:
        vector, names = extract_feature_set(self.prepared, "hog")
        self.assertEqual(vector.size, 4356)
        self.assertEqual(len(names), len(hog_feature_names()))
        self.assertTrue(np.isfinite(vector).all())

    def test_combined_vector_matches_component_concatenation(self) -> None:
        blocks = [extract_feature_set(self.prepared, key) for key in ("color", "lbp", "hog")]
        combined, names = extract_feature_set(self.prepared, "combined")
        expected = np.concatenate([block[0] for block in blocks])
        self.assertEqual(combined.size, 4426)
        self.assertEqual(len(names), 4426)
        np.testing.assert_array_equal(combined, expected)
        self.assertTrue(np.isfinite(combined).all())

    def test_invalid_image_error_includes_path(self) -> None:
        project_root = Path(__file__).resolve().parents[1]
        with tempfile.TemporaryDirectory(dir=project_root) as temporary_directory:
            path = Path(temporary_directory) / "broken.jpg"
            path.write_text("not an image", encoding="utf-8")
            with self.assertRaisesRegex(ImagePreprocessingError, "broken.jpg"):
                preprocess_image(path)


if __name__ == "__main__":
    unittest.main()
