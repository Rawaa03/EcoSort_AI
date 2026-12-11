"""Explicit single-image inference helpers for the E3 classical pipeline."""

from dataclasses import dataclass
from pathlib import Path

import numpy as np
from PIL import Image

from ecosort_improvement.data.image_preprocessing import (
    preprocess_image,
    preprocess_pillow_image,
)
from ecosort_improvement.inference.common import CLASS_NAMES, ClassPrediction


E3_FEATURE_SET = "Color + LBP"
E3_FEATURE_DIMENSION = 70
E3_COMPONENT_DIMENSIONS = (60, 10)


@dataclass(frozen=True, slots=True)
class LoadedE3Predictor:
    """A caller-explicitly loaded estimator and its verified class ordering."""

    estimator: object
    class_order: tuple[str, ...]
    feature_dimension: int = E3_FEATURE_DIMENSION


def prepare_e3_rgb_image(rgb_image: np.ndarray) -> np.ndarray:
    """Validate an in-memory RGB uint8 image and apply the 96x96 study resize."""

    if not isinstance(rgb_image, np.ndarray):
        raise TypeError("rgb_image must be a NumPy array")
    if rgb_image.ndim != 3 or rgb_image.shape[2] != 3:
        raise ValueError("rgb_image must have shape (height, width, 3) in RGB order")
    if rgb_image.dtype != np.uint8:
        raise TypeError("rgb_image must have dtype uint8")
    return preprocess_pillow_image(Image.fromarray(rgb_image, mode="RGB"))


def prepare_e3_pillow_image(image: Image.Image) -> np.ndarray:
    """Apply EXIF correction, RGB conversion and 96x96 LANCZOS resizing."""

    return preprocess_pillow_image(image)


def prepare_e3_image_path(image_path: str | Path) -> np.ndarray:
    """Load only the explicitly supplied image path using study preprocessing."""

    return preprocess_image(image_path)


def extract_e3_features_from_rgb(rgb_image: np.ndarray) -> np.ndarray:
    """Return E3's 70 features in canonical Color(60), then LBP(10) order."""

    from ecosort_improvement.features.extractor import extract_feature_set

    resized = prepare_e3_rgb_image(rgb_image)
    vector = extract_feature_set(resized, E3_FEATURE_SET)
    _validate_e3_vector(vector)
    return vector


def extract_e3_features_from_pillow(image: Image.Image) -> np.ndarray:
    """Extract E3 features from a loaded Pillow image without reading a path."""

    from ecosort_improvement.features.extractor import extract_feature_set

    resized = prepare_e3_pillow_image(image)
    vector = extract_feature_set(resized, E3_FEATURE_SET)
    _validate_e3_vector(vector)
    return vector


def extract_e3_features_from_path(image_path: str | Path) -> np.ndarray:
    """Preprocess an explicitly supplied image path and extract E3 features."""

    from ecosort_improvement.features.extractor import extract_feature_set

    resized = prepare_e3_image_path(image_path)
    vector = extract_feature_set(resized, E3_FEATURE_SET)
    _validate_e3_vector(vector)
    return vector


def load_e3_predictor(model_path: str | Path) -> LoadedE3Predictor:
    """Load the caller-supplied E3 artifact; never called during module import.

    The saved model's class labels must be the verified class strings in the
    fixed study order. Model loading is explicit because joblib artifacts can
    execute pickle payloads; callers must supply a trusted artifact.
    """

    if not isinstance(model_path, (str, Path)):
        raise TypeError("model_path must be a string or pathlib.Path")
    try:
        import joblib
    except ModuleNotFoundError as exc:
        raise ImportError("Loading the E3 pipeline requires joblib") from exc

    estimator = joblib.load(model_path)
    feature_count = getattr(estimator, "n_features_in_", None)
    if feature_count != E3_FEATURE_DIMENSION:
        raise ValueError(
            f"E3 pipeline must accept {E3_FEATURE_DIMENSION} features; "
            f"got {feature_count!r}"
        )
    classes = getattr(estimator, "classes_", None)
    if classes is None:
        raise ValueError("Loaded E3 pipeline does not expose classes_")
    model_classes = tuple(str(label) for label in classes)
    if model_classes != CLASS_NAMES:
        raise ValueError(
            "E3 pipeline class order does not match the verified study order"
        )
    return LoadedE3Predictor(estimator, model_classes)


def predict_e3_features(
    predictor: LoadedE3Predictor, features: np.ndarray
) -> ClassPrediction:
    """Predict one already extracted E3 feature vector."""

    if not isinstance(predictor, LoadedE3Predictor):
        raise TypeError("predictor must be a LoadedE3Predictor")
    vector = np.asarray(features)
    _validate_e3_vector(vector)
    raw = np.asarray(predictor.estimator.predict(vector.reshape(1, -1)))
    if raw.shape != (1,):
        raise ValueError(f"E3 predictor returned unexpected shape {raw.shape}")
    label = str(raw[0])
    if label not in predictor.class_order:
        raise ValueError(f"E3 predictor returned unknown class label {label!r}")
    return ClassPrediction(label=label, class_order=predictor.class_order)


def predict_e3_from_rgb(
    predictor: LoadedE3Predictor, rgb_image: np.ndarray
) -> ClassPrediction:
    """Preprocess and classify one in-memory RGB uint8 image."""

    return predict_e3_features(predictor, extract_e3_features_from_rgb(rgb_image))


def predict_e3_from_path(
    predictor: LoadedE3Predictor, image_path: str | Path
) -> ClassPrediction:
    """Preprocess and classify one explicitly supplied image path."""

    return predict_e3_features(predictor, extract_e3_features_from_path(image_path))


def _validate_e3_vector(features: np.ndarray) -> None:
    if not isinstance(features, np.ndarray):
        raise TypeError("features must be a NumPy array")
    if features.shape != (E3_FEATURE_DIMENSION,):
        raise ValueError(
            f"E3 features must have shape ({E3_FEATURE_DIMENSION},), "
            f"got {features.shape}"
        )
    if features.dtype != np.float32:
        raise TypeError(f"E3 features must have dtype float32, got {features.dtype}")
    if not np.isfinite(features).all():
        raise ValueError("E3 feature vector contains NaN or infinity")
