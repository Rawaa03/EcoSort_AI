"""Histogram of Oriented Gradients (HOG) shape/edge descriptor."""

from __future__ import annotations

import numpy as np
from skimage.feature import hog

from .preprocessing import IMAGE_SIZE, PreprocessedImage

HOG_ORIENTATIONS = 9
HOG_PIXELS_PER_CELL = (8, 8)
HOG_CELLS_PER_BLOCK = (2, 2)
HOG_BLOCK_NORM = "L2-Hys"


def hog_feature_dimension(image_size: tuple[int, int] = IMAGE_SIZE) -> int:
    cells = tuple(size // cell for size, cell in zip(image_size, HOG_PIXELS_PER_CELL))
    blocks = tuple(cell_count - block_count + 1 for cell_count, block_count in zip(cells, HOG_CELLS_PER_BLOCK))
    if any(count <= 0 for count in blocks):
        raise ValueError("Image is too small for the configured HOG cells and blocks.")
    return int(np.prod(blocks) * np.prod(HOG_CELLS_PER_BLOCK) * HOG_ORIENTATIONS)


def hog_feature_names(image_size: tuple[int, int] = IMAGE_SIZE) -> list[str]:
    return [f"hog_{index:04d}" for index in range(hog_feature_dimension(image_size))]


def extract_hog_features(image: PreprocessedImage) -> np.ndarray:
    """Return the flattened HOG descriptor for the standardized grayscale image."""
    vector = hog(
        image.gray,
        orientations=HOG_ORIENTATIONS,
        pixels_per_cell=HOG_PIXELS_PER_CELL,
        cells_per_block=HOG_CELLS_PER_BLOCK,
        block_norm=HOG_BLOCK_NORM,
        visualize=False,
        feature_vector=True,
    ).astype(np.float32, copy=False)
    expected = hog_feature_dimension(image.gray.shape)
    if vector.size != expected:
        raise RuntimeError(f"HOG feature size mismatch: expected {expected}, got {vector.size}.")
    return vector


def hog_visualization(image: PreprocessedImage) -> np.ndarray:
    """Return the HOG visualization image; intended for diagnostics only."""
    _, visualization = hog(
        image.gray,
        orientations=HOG_ORIENTATIONS,
        pixels_per_cell=HOG_PIXELS_PER_CELL,
        cells_per_block=HOG_CELLS_PER_BLOCK,
        block_norm=HOG_BLOCK_NORM,
        visualize=True,
        feature_vector=True,
    )
    return visualization
