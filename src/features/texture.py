"""Local Binary Pattern (LBP) texture histogram."""

from __future__ import annotations

import numpy as np
from skimage.feature import local_binary_pattern

from .preprocessing import PreprocessedImage

LBP_POINTS = 8
LBP_RADIUS = 1
LBP_METHOD = "uniform"
LBP_BINS = LBP_POINTS + 2


def lbp_feature_names() -> list[str]:
    return [f"lbp_uniform_{index:02d}" for index in range(LBP_BINS)]


def lbp_map(image: PreprocessedImage) -> np.ndarray:
    """Compute the per-pixel uniform LBP code map for visualization."""
    return local_binary_pattern(image.gray_uint8, P=LBP_POINTS, R=LBP_RADIUS, method=LBP_METHOD)


def extract_lbp_features(image: PreprocessedImage) -> np.ndarray:
    """Return a probability-normalized histogram of uniform LBP codes."""
    codes = lbp_map(image)
    counts, _ = np.histogram(codes, bins=np.arange(LBP_BINS + 1), range=(0, LBP_BINS))
    vector = counts.astype(np.float32) / np.float32(codes.size)
    if vector.size != LBP_BINS:
        raise RuntimeError(f"LBP feature size mismatch: got {vector.size} values.")
    return vector
