"""Load aligned Phase 2 metadata and extract features for saved train rows only.

The Phase 2 NPZ stores each key as a separate compressed member. This module
requests only ``image_paths`` and ``y``; it never requests an ``X_*`` member.
Those metadata members decompress in full, after which only train_idx values
are retained or returned. No image is opened until alignment has passed.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Iterator

import numpy as np

from src.data_catalog import CLASS_NAMES, DEFAULT_IMAGE_ROOT, discover_labeled_images
from src.experiments.phase42_config import CANDIDATES
from src.features.extractor import extract_feature_set
from src.features.preprocessing import preprocess_image

ROOT = Path(__file__).resolve().parents[2]
SPLIT_PATH = ROOT / "results" / "phase3" / "split_indices.npz"
FEATURES_PATH = ROOT / "data" / "processed" / "feature_matrices.npz"


def load_train_indices(split_path: Path = SPLIT_PATH) -> np.ndarray:
    """Load only train_idx; do not request or retain the test_idx member."""
    with np.load(Path(split_path), allow_pickle=False) as archive:
        if "train_idx" not in archive.files:
            raise ValueError("Phase 3 split is missing train_idx.")
        indices = np.asarray(archive["train_idx"], dtype=np.int64).copy()
    if indices.ndim != 1 or not len(indices) or len(np.unique(indices)) != len(indices):
        raise ValueError("train_idx must be a non-empty unique one-dimensional array.")
    if len(indices) != 3801:
        raise ValueError(f"Expected the saved 3,801-row training partition; found {len(indices)} rows.")
    return indices


def load_aligned_train_records(
    train_idx: np.ndarray,
    feature_archive_path: Path = FEATURES_PATH,
    image_root: Path = DEFAULT_IMAGE_ROOT,
    expected_rows: int = 4752,
) -> list[Any]:
    """Validate train paths/labels against original Phase 2 order, without pixels.

    Loading the two metadata members through NumPy decompresses both in full.
    Immediately after selection, the complete arrays are deleted; non-training
    entries are never returned, printed, retained, or used for image access.
    """
    indices = np.asarray(train_idx, dtype=np.int64)
    if indices.ndim != 1 or not len(indices) or len(np.unique(indices)) != len(indices):
        raise ValueError("Invalid train_idx: expected unique one-dimensional indices.")
    # Path enumeration establishes the same deterministic row order used by Phase 2.
    # It reads directory entries only; no image bytes are opened here.
    catalog_records = discover_labeled_images(Path(image_root))
    if len(catalog_records) != expected_rows:
        raise ValueError(f"Catalog has {len(catalog_records)} labeled paths; expected {expected_rows}.")
    if indices.min(initial=0) < 0 or indices.max(initial=-1) >= len(catalog_records):
        raise ValueError("train_idx contains indices outside the Phase 2 row order.")
    expected = [catalog_records[int(index)] for index in indices]
    # Discard every non-training catalogue record before loading archive metadata
    # or returning any record to the feature-extraction caller.
    del catalog_records

    with np.load(Path(feature_archive_path), allow_pickle=False) as archive:
        required_metadata = {"image_paths", "y"}
        if not required_metadata.issubset(set(archive.files)):
            raise ValueError("Phase 2 archive is missing image_paths or y metadata.")
        # Do not add any X_* access here. These two metadata members are separate
        # compressed entries; full decompression is documented, then train-only selection.
        full_paths = archive["image_paths"]
        full_labels = archive["y"]
        if full_paths.ndim != 1 or full_labels.ndim != 1:
            raise ValueError("Phase 2 paths and labels must be one-dimensional.")
        if len(full_paths) != expected_rows or len(full_labels) != expected_rows:
            raise ValueError("Phase 2 metadata row count does not match the expected dataset.")
        selected_paths = np.asarray(full_paths[indices]).astype(str, copy=True)
        selected_labels = np.asarray(full_labels[indices]).astype(str, copy=True)
        del full_paths, full_labels

    expected_paths = [record.relative_path.replace("\\", "/") for record in expected]
    expected_labels = [record.label for record in expected]
    if selected_paths.tolist() != expected_paths:
        raise ValueError("Training image paths do not match Phase 2 row ordering exactly.")
    if selected_labels.tolist() != expected_labels:
        raise ValueError("Training labels do not match labels derived from training paths.")
    if len(set(selected_paths.tolist())) != len(indices):
        raise ValueError("Duplicate training paths prevent reliable split isolation.")
    if not set(selected_labels.tolist()).issubset(CLASS_NAMES):
        raise ValueError("Unknown class label found among training rows.")
    # Returning only train-indexed catalog records is the boundary for later image I/O.
    return expected


def _extract_one(record: Any, feature_set: str) -> tuple[np.ndarray, list[str]]:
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


def iter_training_feature_blocks(
    train_idx: np.ndarray,
    feature_archive_path: Path = FEATURES_PATH,
    image_root: Path = DEFAULT_IMAGE_ROOT,
    expected_rows: int = 4752,
) -> Iterator[tuple[str, np.ndarray, np.ndarray]]:
    """Yield one train-only feature block at a time after alignment passes.

    Keeping this as an iterator prevents simultaneous materialization of the
    high-dimensional Combined and Color+HOG blocks. Labels are train-only and
    follow the saved train_idx order.
    """
    records = load_aligned_train_records(train_idx, feature_archive_path, image_root, expected_rows)
    with np.load(Path(feature_archive_path), allow_pickle=False) as archive:
        labels = np.asarray(archive["y"][np.asarray(train_idx, dtype=np.int64)]).astype(str, copy=True)
    families = tuple(dict.fromkeys(candidate.feature_set for candidate in CANDIDATES))
    for family in families:
        rows: list[np.ndarray] = []
        names: list[str] | None = None
        for record in records:
            values, current_names = _extract_one(record, family)
            if names is None:
                names = current_names
            elif current_names != names:
                raise RuntimeError(f"Feature names changed within {family}.")
            rows.append(values)
        matrix = np.vstack(rows).astype(np.float32, copy=False)
        if matrix.shape[0] != len(train_idx) or not np.isfinite(matrix).all():
            raise ValueError(f"Invalid training-only matrix for {family}: {matrix.shape}.")
        yield family, matrix, labels.copy()
