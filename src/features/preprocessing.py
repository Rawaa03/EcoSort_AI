"""Load and standardize images for EcoSort AI's handcrafted descriptors."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
from PIL import Image, ImageOps, UnidentifiedImageError
from skimage.color import rgb2gray, rgb2hsv

IMAGE_SIZE = (96, 96)  # (hauteur, largeur); RealWaste images are square.


@dataclass(frozen=True)
class PreprocessedImage:
    """Consistent image representations used by the feature extractors."""

    rgb: np.ndarray  # uint8, (H, W, 3)
    rgb_float: np.ndarray  # float32 in [0, 1]
    hsv: np.ndarray  # float32 in [0, 1]
    gray: np.ndarray  # float32 in [0, 1], for HOG
    gray_uint8: np.ndarray  # uint8, for LBP
    source: str


class ImagePreprocessingError(ValueError):
    """Raised when an image cannot be decoded or standardized."""


def preprocess_image(
    source: str | Path | Image.Image,
    image_size: tuple[int, int] = IMAGE_SIZE,
) -> PreprocessedImage:
    """Apply EXIF orientation, RGB conversion and fixed-size LANCZOS resize.

    A path is opened in a context manager. Invalid input raises an error with
    its source name instead of being silently skipped.
    """
    if len(image_size) != 2 or any(not isinstance(value, int) or value <= 0 for value in image_size):
        raise ValueError("image_size must contain two positive integers (height, width).")

    if isinstance(source, Image.Image):
        source_name = "<PIL.Image>"
        try:
            rgb_image = ImageOps.exif_transpose(source).convert("RGB")
        except (OSError, ValueError) as exc:
            raise ImagePreprocessingError(f"Cannot preprocess {source_name}: {exc}") from exc
    else:
        path = Path(source)
        source_name = str(path)
        try:
            with Image.open(path) as opened:
                rgb_image = ImageOps.exif_transpose(opened).convert("RGB")
        except (UnidentifiedImageError, OSError, ValueError) as exc:
            raise ImagePreprocessingError(f"Cannot read image '{path}': {exc}") from exc

    width_height = (image_size[1], image_size[0])
    rgb_image = rgb_image.resize(width_height, resample=Image.Resampling.LANCZOS)
    rgb = np.asarray(rgb_image, dtype=np.uint8).copy()
    rgb_float = rgb.astype(np.float32) / np.float32(255.0)
    hsv = rgb2hsv(rgb_float).astype(np.float32, copy=False)
    gray = rgb2gray(rgb_float).astype(np.float32, copy=False)
    gray_uint8 = np.rint(gray * np.float32(255.0)).clip(0, 255).astype(np.uint8)

    return PreprocessedImage(
        rgb=rgb,
        rgb_float=rgb_float,
        hsv=hsv,
        gray=gray,
        gray_uint8=gray_uint8,
        source=source_name,
    )
