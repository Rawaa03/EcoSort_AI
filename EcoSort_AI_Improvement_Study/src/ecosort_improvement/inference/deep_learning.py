"""Lazy inference helpers for EfficientNetB0 and corrected MobileNetV3Large."""

from dataclasses import dataclass
from pathlib import Path
from typing import Callable

import numpy as np

from ecosort_improvement.deep_learning.preprocessing import (
    preprocess_image_path,
    preprocess_rgb_tensor,
)
from ecosort_improvement.inference.common import CLASS_NAMES, ClassPrediction


SUPPORTED_ARCHITECTURES = {
    "efficientnetb0": "EfficientNetB0",
    "mobilenetv3large": "MobileNetV3Large",
}
INPUT_SHAPE = (224, 224, 3)


@dataclass(frozen=True, slots=True)
class LoadedDeepLearningPredictor:
    """A model explicitly loaded by the caller and its preprocessing contract."""

    model: object
    architecture: str
    class_order: tuple[str, ...]
    efficientnet_include_preprocessing: bool | None = None


def canonical_architecture(architecture: str) -> str:
    """Normalize and validate one of the two supported inference architectures."""

    if not isinstance(architecture, str):
        raise TypeError("architecture must be a string")
    key = "".join(character for character in architecture.casefold() if character.isalnum())
    if key not in SUPPORTED_ARCHITECTURES:
        raise ValueError(f"Unsupported inference architecture: {architecture!r}")
    return key


def load_deep_learning_predictor(
    checkpoint_path: str | Path,
    architecture: str,
    *,
    efficientnet_include_preprocessing: bool | None = None,
) -> LoadedDeepLearningPredictor:
    """Explicitly load a caller-supplied Keras model, with shape checks only.

    The path is never inferred. Input/output shapes do not prove checkpoint
    provenance, internal preprocessing, head semantics, or class-index order.
    The caller must independently establish those before using this loader.
    """

    if not isinstance(checkpoint_path, (str, Path)):
        raise TypeError("checkpoint_path must be a string or pathlib.Path")
    architecture_key = canonical_architecture(architecture)
    if architecture_key == "efficientnetb0":
        if efficientnet_include_preprocessing is None:
            raise ValueError(
                "EfficientNetB0 include_preprocessing is unresolved; "
                "pass an explicit verified True/False choice"
            )
        if not isinstance(efficientnet_include_preprocessing, bool):
            raise TypeError("efficientnet_include_preprocessing must be bool")
    elif efficientnet_include_preprocessing is not None:
        raise ValueError(
            "efficientnet_include_preprocessing applies only to EfficientNetB0"
        )

    tf = _require_tensorflow()
    model = tf.keras.models.load_model(checkpoint_path, compile=False)
    _validate_loaded_model_shapes(model)
    return LoadedDeepLearningPredictor(
        model=model,
        architecture=SUPPORTED_ARCHITECTURES[architecture_key],
        class_order=CLASS_NAMES,
        efficientnet_include_preprocessing=efficientnet_include_preprocessing,
    )


def preprocess_deep_learning_rgb(
    rgb_image: np.ndarray,
    architecture: str,
    *,
    efficientnet_include_preprocessing: bool | None = None,
    external_preprocessor: Callable[[object], object] | None = None,
) -> object:
    """Resize an in-memory RGB uint8 image and apply the verified DL profile.

    EfficientNetB0 always requires the caller to state whether its loaded
    model has embedded preprocessing. If it does not, supply the exact
    externally verified preprocessing callable; none is guessed here.
    """

    architecture_key = canonical_architecture(architecture)
    _validate_rgb_array(rgb_image)
    _validate_preprocessing_choice(
        architecture_key,
        efficientnet_include_preprocessing,
        external_preprocessor,
    )
    profile = (
        "mobilenetv3_recovery"
        if architecture_key == "mobilenetv3large"
        else "dl2_comparison"
    )
    prepared = preprocess_rgb_tensor(rgb_image, architecture_key, profile)
    return _apply_external_preprocessor(
        prepared,
        architecture_key,
        efficientnet_include_preprocessing,
        external_preprocessor,
    )


def preprocess_deep_learning_path(
    image_path: str | Path,
    architecture: str,
    *,
    efficientnet_include_preprocessing: bool | None = None,
    external_preprocessor: Callable[[object], object] | None = None,
) -> object:
    """Decode one explicitly supplied JPEG path using the study's TF pipeline."""

    if not isinstance(image_path, (str, Path)):
        raise TypeError("image_path must be a string or pathlib.Path")
    architecture_key = canonical_architecture(architecture)
    _validate_preprocessing_choice(
        architecture_key,
        efficientnet_include_preprocessing,
        external_preprocessor,
    )
    profile = (
        "mobilenetv3_recovery"
        if architecture_key == "mobilenetv3large"
        else "dl2_comparison"
    )
    prepared = preprocess_image_path(image_path, architecture_key, profile)
    return _apply_external_preprocessor(
        prepared,
        architecture_key,
        efficientnet_include_preprocessing,
        external_preprocessor,
    )


def decode_class_probabilities(
    probabilities: np.ndarray,
    class_order: tuple[str, ...] = CLASS_NAMES,
) -> ClassPrediction:
    """Map one finite nine-class probability vector to its verified label."""

    values = np.asarray(probabilities)
    if values.shape != (len(class_order),):
        raise ValueError(
            f"probabilities must have shape ({len(class_order)},), got {values.shape}"
        )
    if len(class_order) != len(CLASS_NAMES) or tuple(class_order) != CLASS_NAMES:
        raise ValueError("class_order must match the verified nine-class order")
    if not np.issubdtype(values.dtype, np.number) or not np.isfinite(values).all():
        raise ValueError("probabilities must contain finite numeric values")
    index = int(np.argmax(values))
    return ClassPrediction(
        label=class_order[index],
        class_order=class_order,
        scores=tuple(float(value) for value in values),
    )


def predict_deep_learning_preprocessed(
    predictor: LoadedDeepLearningPredictor, image_tensor: object
) -> ClassPrediction:
    """Predict one image tensor already prepared by this module's preprocessing."""

    if not isinstance(predictor, LoadedDeepLearningPredictor):
        raise TypeError("predictor must be a LoadedDeepLearningPredictor")
    tf = _require_tensorflow()
    tensor = tf.convert_to_tensor(image_tensor, dtype=tf.float32)
    if tuple(tensor.shape) != INPUT_SHAPE:
        raise ValueError(f"image_tensor must have shape {INPUT_SHAPE}")
    probabilities = predictor.model.predict(tf.expand_dims(tensor, axis=0), verbose=0)
    values = np.asarray(probabilities)
    if values.shape != (1, len(CLASS_NAMES)):
        raise ValueError(f"Model returned unexpected prediction shape {values.shape}")
    return decode_class_probabilities(values[0], predictor.class_order)


def predict_deep_learning_from_rgb(
    predictor: LoadedDeepLearningPredictor,
    rgb_image: np.ndarray,
    *,
    external_preprocessor: Callable[[object], object] | None = None,
) -> ClassPrediction:
    """Preprocess and predict one supplied RGB uint8 array."""

    prepared = preprocess_deep_learning_rgb(
        rgb_image,
        predictor.architecture,
        efficientnet_include_preprocessing=predictor.efficientnet_include_preprocessing,
        external_preprocessor=external_preprocessor,
    )
    return predict_deep_learning_preprocessed(predictor, prepared)


def predict_deep_learning_from_path(
    predictor: LoadedDeepLearningPredictor,
    image_path: str | Path,
    *,
    external_preprocessor: Callable[[object], object] | None = None,
) -> ClassPrediction:
    """Preprocess and predict one explicitly supplied JPEG path."""

    prepared = preprocess_deep_learning_path(
        image_path,
        predictor.architecture,
        efficientnet_include_preprocessing=predictor.efficientnet_include_preprocessing,
        external_preprocessor=external_preprocessor,
    )
    return predict_deep_learning_preprocessed(predictor, prepared)


def _validate_preprocessing_choice(
    architecture_key: str,
    include_preprocessing: bool | None,
    external_preprocessor: Callable[[object], object] | None,
) -> None:
    if architecture_key == "efficientnetb0":
        if include_preprocessing is None:
            raise ValueError(
                "EfficientNetB0 include_preprocessing is unresolved; "
                "pass an explicit verified True/False choice"
            )
        if not isinstance(include_preprocessing, bool):
            raise TypeError("efficientnet_include_preprocessing must be bool")
        if include_preprocessing and external_preprocessor is not None:
            raise ValueError(
                "Do not pass an external preprocessor when model preprocessing is enabled"
            )
        if not include_preprocessing and not callable(external_preprocessor):
            raise ValueError(
                "A verified external_preprocessor is required when EfficientNet "
                "include_preprocessing is False"
            )
    elif include_preprocessing is not None or external_preprocessor is not None:
        raise ValueError(
            "EfficientNet preprocessing options apply only to EfficientNetB0"
        )


def _apply_external_preprocessor(
    prepared: object,
    architecture_key: str,
    include_preprocessing: bool | None,
    external_preprocessor: Callable[[object], object] | None,
) -> object:
    if architecture_key == "efficientnetb0" and include_preprocessing is False:
        assert external_preprocessor is not None
        return external_preprocessor(prepared)
    return prepared


def _validate_rgb_array(rgb_image: np.ndarray) -> None:
    if not isinstance(rgb_image, np.ndarray):
        raise TypeError("rgb_image must be a NumPy array")
    if rgb_image.ndim != 3 or rgb_image.shape[2] != 3:
        raise ValueError("rgb_image must have shape (height, width, 3) in RGB order")
    if rgb_image.dtype != np.uint8:
        raise TypeError("rgb_image must have dtype uint8 with values in [0,255]")


def _validate_loaded_model_shapes(model: object) -> None:
    input_shape = getattr(model, "input_shape", None)
    output_shape = getattr(model, "output_shape", None)
    if input_shape != (None, *INPUT_SHAPE):
        raise ValueError(f"Loaded model has incompatible input shape: {input_shape!r}")
    if output_shape != (None, len(CLASS_NAMES)):
        raise ValueError(f"Loaded model has incompatible output shape: {output_shape!r}")


def _require_tensorflow():
    try:
        import tensorflow as tf
    except ModuleNotFoundError as exc:
        raise ImportError("Deep-learning inference requires TensorFlow") from exc
    return tf
