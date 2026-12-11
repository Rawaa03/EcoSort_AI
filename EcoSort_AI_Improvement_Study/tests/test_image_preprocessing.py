"""Synthetic temporary-image tests for the image preprocessing boundary."""

import tempfile
import unittest
from pathlib import Path

import numpy as np
from PIL import Image, ImageOps

from ecosort_improvement.data.image_preprocessing import (
    ImagePreprocessingError,
    preprocess_image,
    preprocess_pillow_image,
)


class ImagePreprocessingTests(unittest.TestCase):
    def test_returns_rgb_uint8_at_expected_dimensions(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            image_path = Path(directory) / "synthetic_gray.png"
            Image.new("L", (31, 17), color=123).save(image_path)

            result = preprocess_image(image_path)

        self.assertEqual(result.shape, (96, 96, 3))
        self.assertEqual(result.dtype, np.uint8)
        np.testing.assert_array_equal(result[48, 48], np.array([123, 123, 123], dtype=np.uint8))

    def test_converts_palette_image_to_rgb(self) -> None:
        palette_image = Image.new("P", (12, 9), color=1)
        palette = [0, 0, 0, 20, 140, 230] + [0, 0, 0] * 254
        palette_image.putpalette(palette)

        result = preprocess_pillow_image(palette_image)

        self.assertEqual(result.shape, (96, 96, 3))
        np.testing.assert_array_equal(result[40, 40], np.array([20, 140, 230], dtype=np.uint8))

    def test_corrects_exif_orientation_before_resizing(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            image_path = Path(directory) / "synthetic_exif.jpg"
            source = Image.new("RGB", (40, 20), color=(240, 10, 10))
            # An asymmetric blue patch makes the 90-degree orientation visible.
            for x in range(2, 12):
                for y in range(2, 18):
                    source.putpixel((x, y), (10, 20, 240))
            exif = source.getexif()
            exif[274] = 6  # Rotate 90 degrees clockwise for display.
            source.save(image_path, exif=exif, quality=100)

            result = preprocess_image(image_path)
            with Image.open(image_path) as reopened:
                expected = np.asarray(
                    ImageOps.exif_transpose(reopened)
                    .convert("RGB")
                    .resize((96, 96), Image.Resampling.LANCZOS),
                    dtype=np.uint8,
                )
                without_orientation = np.asarray(
                    reopened.convert("RGB").resize((96, 96), Image.Resampling.LANCZOS),
                    dtype=np.uint8,
                )

        np.testing.assert_array_equal(result, expected)
        self.assertFalse(np.array_equal(result, without_orientation))

    def test_loaded_pillow_image_is_not_closed_or_mutated(self) -> None:
        image = Image.new("RGB", (20, 10), color=(25, 50, 75))

        result = preprocess_pillow_image(image)

        self.assertEqual(result.shape, (96, 96, 3))
        self.assertEqual(image.size, (20, 10))
        self.assertEqual(image.getpixel((0, 0)), (25, 50, 75))

    def test_unreadable_path_has_clear_error_and_path(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            image_path = Path(directory) / "not_an_image.bin"
            image_path.write_bytes(b"synthetic invalid image content")

            with self.assertRaises(ImagePreprocessingError) as raised:
                preprocess_image(image_path)
            self.assertIn(str(image_path), str(raised.exception))

    def test_missing_path_has_clear_error_and_path(self) -> None:
        missing_path = Path(tempfile.gettempdir()) / "ecosort_synthetic_missing_image.png"
        with self.assertRaises(ImagePreprocessingError) as raised:
            preprocess_image(missing_path)
        self.assertIn(str(missing_path), str(raised.exception))

    def test_rejects_non_pillow_object(self) -> None:
        with self.assertRaisesRegex(TypeError, "PIL.Image.Image"):
            preprocess_pillow_image("not a Pillow image")  # type: ignore[arg-type]

    def test_output_matches_feature_extractor_input_contract(self) -> None:
        synthetic = Image.new("RGB", (15, 27), color=(10, 100, 200))
        output = preprocess_pillow_image(synthetic)

        # Color, LBP and HOG modules all require this exact array contract.
        self.assertIsInstance(output, np.ndarray)
        self.assertEqual(output.shape, (96, 96, 3))
        self.assertEqual(output.dtype, np.uint8)


if __name__ == "__main__":
    unittest.main()
