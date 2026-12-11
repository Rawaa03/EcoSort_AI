"""Compose the study's handcrafted feature families in stable order."""

from collections.abc import Sequence

import numpy as np

from .color import COLOR_FEATURE_DIMENSION, extract_color_features
from .hog import HOG_FEATURE_DIMENSION, extract_hog_features
from .lbp import LBP_FEATURE_DIMENSION, extract_lbp_features


FEATURE_COMPONENTS: dict[str, tuple[str, ...]] = {
    "color": ("color",),
    "lbp": ("lbp",),
    "hog": ("hog",),
    "color + lbp": ("color", "lbp"),
    "color + hog": ("color", "hog"),
    "lbp + hog": ("lbp", "hog"),
    "color + lbp + hog": ("color", "lbp", "hog"),
}

_FEATURE_FUNCTIONS = {
    "color": extract_color_features,
    "lbp": extract_lbp_features,
    "hog": extract_hog_features,
}
_FEATURE_DIMENSIONS = {
    "color": COLOR_FEATURE_DIMENSION,
    "lbp": LBP_FEATURE_DIMENSION,
    "hog": HOG_FEATURE_DIMENSION,
}


def extract_feature_set(rgb_image: np.ndarray, feature_set: str) -> np.ndarray:
    """Extract one supported feature set as a 1D float32 vector.

    Combined sets always concatenate components in the notebook's canonical
    order: Color, then LBP, then HOG, omitting unrequested components.
    """

    if not isinstance(feature_set, str):
        raise TypeError("feature_set must be a string")
    key = " ".join(feature_set.strip().casefold().split())
    if key not in FEATURE_COMPONENTS:
        supported = ", ".join(FEATURE_COMPONENTS)
        raise ValueError(f"Unsupported feature_set {feature_set!r}. Use: {supported}")

    components = FEATURE_COMPONENTS[key]
    vectors = [_FEATURE_FUNCTIONS[name](rgb_image) for name in components]
    result = vectors[0] if len(vectors) == 1 else np.concatenate(vectors)
    expected_size = sum(_FEATURE_DIMENSIONS[name] for name in components)
    if result.shape != (expected_size,) or result.dtype != np.float32:
        raise ValueError("Feature composition produced an invalid vector")
    return result


def supported_feature_sets() -> tuple[str, ...]:
    """Return the supported feature-set labels in stable display order."""

    return tuple(FEATURE_COMPONENTS)


def feature_set_dimension(feature_set: str) -> int:
    """Return the expected vector width for a supported feature set."""

    if not isinstance(feature_set, str):
        raise TypeError("feature_set must be a string")
    key = " ".join(feature_set.strip().casefold().split())
    if key not in FEATURE_COMPONENTS:
        raise ValueError(f"Unsupported feature_set: {feature_set!r}")
    return sum(_FEATURE_DIMENSIONS[name] for name in FEATURE_COMPONENTS[key])
