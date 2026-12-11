"""RGB/HSV histograms and per-channel color statistics."""

from __future__ import annotations

import numpy as np

from .preprocessing import PreprocessedImage

COLOR_HISTOGRAM_BINS = 8
COLOR_CHANNELS = (("r", 0), ("g", 1), ("b", 2))
HSV_CHANNELS = (("h", 0), ("s", 1), ("v", 2))


def color_feature_names() -> list[str]:
    names = [
        f"{space}_hist_{channel}_{bin_index:02d}"
        for space, channels in (("rgb", COLOR_CHANNELS), ("hsv", HSV_CHANNELS))
        for channel, _ in channels
        for bin_index in range(COLOR_HISTOGRAM_BINS)
    ]
    for statistic in ("mean", "std"):
        names.extend(f"{space}_{statistic}_{channel}" for space, channels in (("rgb", COLOR_CHANNELS), ("hsv", HSV_CHANNELS)) for channel, _ in channels)
    return names


def extract_color_features(image: PreprocessedImage) -> np.ndarray:
    """Return 48 normalized RGB/HSV histogram bins plus 12 statistics."""
    blocks: list[np.ndarray] = []
    for channels in (image.rgb_float, image.hsv):
        for channel_index in range(3):
            values = channels[:, :, channel_index]
            counts, _ = np.histogram(values, bins=COLOR_HISTOGRAM_BINS, range=(0.0, 1.0))
            histogram = counts.astype(np.float32) / np.float32(values.size)
            blocks.append(histogram)

    for channels in (image.rgb_float, image.hsv):
        blocks.append(channels.mean(axis=(0, 1), dtype=np.float64).astype(np.float32))
    for channels in (image.rgb_float, image.hsv):
        blocks.append(channels.std(axis=(0, 1), dtype=np.float64).astype(np.float32))

    vector = np.concatenate(blocks).astype(np.float32, copy=False)
    if vector.size != len(color_feature_names()):
        raise RuntimeError(f"Color feature size mismatch: got {vector.size} values.")
    return vector
