"""Public API for separate and combined handcrafted feature sets."""

from __future__ import annotations

from typing import Literal

import numpy as np

from .color import color_feature_names, extract_color_features
from .hog import extract_hog_features, hog_feature_names
from .preprocessing import PreprocessedImage
from .texture import extract_lbp_features, lbp_feature_names

FEATURE_SETS = ("color", "lbp", "hog", "combined")
FeatureSet = Literal["color", "lbp", "hog", "combined"]


def extract_feature_set(image: PreprocessedImage, feature_set: FeatureSet) -> tuple[np.ndarray, list[str]]:
    """Extract a requested feature family and return its vector and column names."""
    if feature_set == "color":
        values, names = extract_color_features(image), color_feature_names()
    elif feature_set == "lbp":
        values, names = extract_lbp_features(image), lbp_feature_names()
    elif feature_set == "hog":
        values, names = extract_hog_features(image), hog_feature_names(image.gray.shape)
    elif feature_set == "combined":
        values = np.concatenate((
            extract_color_features(image),
            extract_lbp_features(image),
            extract_hog_features(image),
        )).astype(np.float32, copy=False)
        names = color_feature_names() + lbp_feature_names() + hog_feature_names(image.gray.shape)
    else:
        raise ValueError(f"Unknown feature_set {feature_set!r}; choose from {FEATURE_SETS}.")

    if values.ndim != 1 or values.size != len(names):
        raise RuntimeError(f"Feature vector and name lengths differ for {feature_set}.")
    if not np.isfinite(values).all():
        raise ValueError(f"Non-finite values encountered in the {feature_set} feature vector for {image.source}.")
    return values, names
