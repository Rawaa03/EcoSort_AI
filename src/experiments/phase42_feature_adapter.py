"""Feature-block adapter for reconstructed training records only."""

from __future__ import annotations

import numpy as np

from src.features.extractor import extract_feature_set
from src.features.preprocessing import preprocess_image


def extract_record_features(record: object, feature_set: str) -> tuple[np.ndarray, list[str]]:
    image = preprocess_image(record.path)
    if feature_set in {"color", "lbp", "hog", "combined"}:
        return extract_feature_set(image, feature_set)
    if feature_set == "color_lbp":
        color, color_names = extract_feature_set(image, "color")
        lbp, lbp_names = extract_feature_set(image, "lbp")
        return np.concatenate((color, lbp)).astype(np.float32, copy=False), color_names + lbp_names
    if feature_set == "color_hog":
        color, color_names = extract_feature_set(image, "color")
        hog, hog_names = extract_feature_set(image, "hog")
        return np.concatenate((color, hog)).astype(np.float32, copy=False), color_names + hog_names
    raise ValueError(f"Unknown Phase 4.2 feature set: {feature_set}")
