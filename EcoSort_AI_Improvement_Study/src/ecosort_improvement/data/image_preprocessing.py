"""Pillow preprocessing for classical Improvement Study image features."""

from pathlib import Path

import numpy as np
from PIL import Image, ImageOps, UnidentifiedImageError


IMAGE_SIZE = (96, 96)


class ImagePreprocessingError(ValueError):
    """Raised when an image cannot be decoded or converted as required."""


def preprocess_pillow_image(image: Image.Image) -> np.ndarray:
    """Convert a loaded Pillow image to EXIF-corrected 96x96 RGB uint8.

    The operation order matches the original notebook: apply EXIF orientation,
    convert to RGB, resize with Pillow LANCZOS, then return a NumPy array.
    No normalization, augmentation, crop, or other transformation is applied.
    The caller retains ownership of the supplied Pillow image.
    """

    if not isinstance(image, Image.Image):
        raise TypeError("image must be a PIL.Image.Image instance")

    try:
        oriented = ImageOps.exif_transpose(image)
        rgb_image = oriented.convert("RGB")
        resized = rgb_image.resize(IMAGE_SIZE, Image.Resampling.LANCZOS)
        result = np.asarray(resized, dtype=np.uint8)
    except (OSError, ValueError, TypeError) as exc:
        raise ImagePreprocessingError("Unable to preprocess the supplied Pillow image") from exc

    if result.shape != (96, 96, 3) or result.dtype != np.uint8:
        raise ImagePreprocessingError(
            f"Preprocessing produced unexpected array shape/dtype: "
            f"{result.shape}, {result.dtype}"
        )
    return result


def preprocess_image(image_path: str | Path) -> np.ndarray:
    """Load an image path and return an EXIF-corrected 96x96 RGB uint8 array."""

    if not isinstance(image_path, (str, Path)):
        raise TypeError("image_path must be a string or pathlib.Path")

    path = Path(image_path)
    try:
        with Image.open(path) as image:
            return preprocess_pillow_image(image)
    except (OSError, ValueError, UnidentifiedImageError) as exc:
        raise ImagePreprocessingError(f"Unable to read or preprocess image: {path}") from exc
