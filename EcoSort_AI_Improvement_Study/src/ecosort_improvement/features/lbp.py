"""Local Binary Pattern texture descriptor used in the study."""

import numpy as np
from skimage.color import rgb2gray
from skimage.feature import local_binary_pattern


LBP_FEATURE_DIMENSION = 10
LBP_POINTS = 8
LBP_RADIUS = 1
LBP_METHOD = "uniform"
LBP_HISTOGRAM_RANGE = (0, 10)


def extract_lbp_features(rgb_image: np.ndarray) -> np.ndarray:
    """Return a normalized 10-bin float32 LBP histogram.

    Input is a 96x96 uint8 RGB array. It is converted to grayscale, scaled
    back to uint8 using the notebook's clip-and-cast operation, then encoded
    with P=8, R=1, ``uniform`` LBP. Ten bins over [0, 10) are normalized to
    sum to one.
    """

    image = _validate_rgb_image(rgb_image)
    gray = rgb2gray(image)
    gray_uint8 = np.clip(gray * 255, 0, 255).astype(np.uint8)
    lbp_image = local_binary_pattern(
        gray_uint8,
        P=LBP_POINTS,
        R=LBP_RADIUS,
        method=LBP_METHOD,
    )
    histogram, _ = np.histogram(
        lbp_image,
        bins=LBP_FEATURE_DIMENSION,
        range=LBP_HISTOGRAM_RANGE,
    )
    histogram = histogram.astype(np.float64)
    histogram /= histogram.sum()
    result = histogram.astype(np.float32)

    if result.shape != (LBP_FEATURE_DIMENSION,) or not np.isfinite(result).all():
        raise ValueError("LBP extraction produced an invalid feature vector")
    return result


def _validate_rgb_image(image: np.ndarray) -> np.ndarray:
    if not isinstance(image, np.ndarray):
        raise TypeError("rgb_image must be a NumPy array")
    if image.shape != (96, 96, 3):
        raise ValueError(f"rgb_image must have shape (96, 96, 3), got {image.shape}")
    if image.dtype != np.uint8:
        raise TypeError(f"rgb_image must have dtype uint8, got {image.dtype}")
    return image
