"""Color histogram and channel-statistic descriptors used in the study."""

import numpy as np

try:
    import cv2
except ModuleNotFoundError:  # Keep non-color feature modules importable.
    cv2 = None


COLOR_FEATURE_DIMENSION = 60
HISTOGRAM_BINS_PER_CHANNEL = 8


def extract_color_features(rgb_image: np.ndarray) -> np.ndarray:
    """Return 60 float32 features from a 96x96 uint8 RGB image.

    Ordering matches the Improvement Study notebook: normalized 8-bin
    histograms for R, G, B, H, S, V, followed by mean and standard deviation
    for each of those six channels in the same order. OpenCV's uint8 HSV
    convention is used (H in [0, 180), S/V in [0, 256)).
    """

    image = _validate_rgb_image(rgb_image)
    if cv2 is None:
        raise ImportError(
            "Color extraction requires OpenCV (cv2) for the study's "
            "RGB-to-HSV conversion. Install the project's declared dependency."
        )
    hsv = cv2.cvtColor(image, cv2.COLOR_RGB2HSV)

    channels = (
        image[:, :, 0], image[:, :, 1], image[:, :, 2],
        hsv[:, :, 0], hsv[:, :, 1], hsv[:, :, 2],
    )
    channel_ranges = (
        (0, 256), (0, 256), (0, 256),
        (0, 180), (0, 256), (0, 256),
    )

    features: list[float] = []
    for channel, value_range in zip(channels, channel_ranges):
        histogram, _ = np.histogram(
            channel,
            bins=HISTOGRAM_BINS_PER_CHANNEL,
            range=value_range,
        )
        histogram = histogram.astype(np.float64)
        histogram /= histogram.sum()
        features.extend(histogram)

    normalized_channels = (
        image[:, :, 0].astype(np.float64) / 255.0,
        image[:, :, 1].astype(np.float64) / 255.0,
        image[:, :, 2].astype(np.float64) / 255.0,
        hsv[:, :, 0].astype(np.float64) / 180.0,
        hsv[:, :, 1].astype(np.float64) / 255.0,
        hsv[:, :, 2].astype(np.float64) / 255.0,
    )
    for channel in normalized_channels:
        features.extend((float(channel.mean()), float(channel.std())))

    result = np.asarray(features, dtype=np.float32)
    if result.shape != (COLOR_FEATURE_DIMENSION,) or not np.isfinite(result).all():
        raise ValueError("Color extraction produced an invalid feature vector")
    return result


def _validate_rgb_image(image: np.ndarray) -> np.ndarray:
    if not isinstance(image, np.ndarray):
        raise TypeError("rgb_image must be a NumPy array")
    if image.shape != (96, 96, 3):
        raise ValueError(f"rgb_image must have shape (96, 96, 3), got {image.shape}")
    if image.dtype != np.uint8:
        raise TypeError(f"rgb_image must have dtype uint8, got {image.dtype}")
    return image
