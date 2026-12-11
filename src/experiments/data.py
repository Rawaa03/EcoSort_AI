"""Load and validate the immutable Phase 2 feature artifacts."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np

FEATURE_KEYS = {"color": "X_color", "lbp": "X_lbp", "hog": "X_hog", "combined": "X_combined"}


@dataclass(frozen=True)
class FeatureDataset:
    matrices: dict[str, np.ndarray]
    labels: np.ndarray
    image_paths: np.ndarray
    class_names: tuple[str, ...]


def load_feature_dataset(matrix_path: Path, manifest_path: Path) -> FeatureDataset:
    """Load matrices and reject alignment, dimension, label, path, or value errors."""
    matrix_path, manifest_path = Path(matrix_path), Path(manifest_path)
    with manifest_path.open(encoding="utf-8") as handle:
        manifest = json.load(handle)
    archive = np.load(matrix_path, allow_pickle=False)
    required = {*FEATURE_KEYS.values(), "y", "image_paths"}
    missing = required.difference(archive.files)
    if missing:
        raise ValueError(f"Matrices missing required arrays: {sorted(missing)}")
    labels = archive["y"]
    image_paths = archive["image_paths"]
    classes = tuple(manifest["classes"])
    if labels.ndim != 1 or image_paths.ndim != 1:
        raise ValueError("Labels and image paths must be one-dimensional.")
    if not len(labels) or len(labels) != len(image_paths):
        raise ValueError("Labels and image paths must have the same non-zero length.")
    if len(set(image_paths.tolist())) != len(image_paths):
        raise ValueError("Duplicate image paths found; split independence cannot be guaranteed.")
    if set(labels.tolist()) != set(classes):
        raise ValueError("Observed labels do not exactly match manifest classes.")
    matrices: dict[str, np.ndarray] = {}
    expected_features = manifest["feature_sets"]
    for name, key in FEATURE_KEYS.items():
        if key not in archive:
            raise ValueError(f"Missing feature matrix {key}.")
        matrix = archive[key]
        expected_shape = tuple(expected_features[name]["shape"])
        if matrix.ndim != 2 or matrix.shape != (len(labels), expected_shape[1]):
            raise ValueError(f"{key} has shape {matrix.shape}; expected {(len(labels), expected_shape[1])}.")
        if not np.isfinite(matrix).all():
            raise ValueError(f"{key} contains NaN or infinite values.")
        matrices[name] = matrix
    return FeatureDataset(matrices, labels, image_paths, classes)
