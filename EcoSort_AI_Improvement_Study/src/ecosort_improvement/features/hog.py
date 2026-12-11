"""Histogram of Oriented Gradients descriptor used in the study."""

import numpy as np
from skimage.color import rgb2gray
from skimage.feature import hog as skimage_hog


HOG_FEATURE_DIMENSION = 4356
HOG_ORIENTATIONS = 9
HOG_PIXELS_PER_CELL = (8, 8)
HOG_CELLS_PER_BLOCK = (2, 2)
HOG_BLOCK_NORM = "L2-Hys"


def extract_hog_features(rgb_image: np.ndarray) -> np.ndarray:
    """Return 4,356 float32 HOG features from a 96x96 uint8 RGB image.

    The image is converted to grayscale with ``skimage.color.rgb2gray``.
    HOG uses 9 orientations, 8x8-pixel cells, 2x2-cell blocks,
    L2-Hys normalization and a flattened feature vector.
    """

    image = _validate_rgb_image(rgb_image)
    gray = rgb2gray(image)
    features = skimage_hog(
        gray,
        orientations=HOG_ORIENTATIONS,
        pixels_per_cell=HOG_PIXELS_PER_CELL,
        cells_per_block=HOG_CELLS_PER_BLOCK,
        block_norm=HOG_BLOCK_NORM,
        feature_vector=True,
    )
    result = features.astype(np.float32)
    if result.shape != (HOG_FEATURE_DIMENSION,) or not np.isfinite(result).all():
        raise ValueError("HOG extraction produced an invalid feature vector")
    return result


def _validate_rgb_image(image: np.ndarray) -> np.ndarray:
    if not isinstance(image, np.ndarray):
        raise TypeError("rgb_image must be a NumPy array")
    if image.shape != (96, 96, 3):
        raise ValueError(f"rgb_image must have shape (96, 96, 3), got {image.shape}")
    if image.dtype != np.uint8:
        raise TypeError(f"rgb_image must have dtype uint8, got {image.dtype}")
    return image
