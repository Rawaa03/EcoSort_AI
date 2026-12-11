"""TensorFlow model configurations and architecture factory for the study.

The registry is usable without TensorFlow. Model construction imports
TensorFlow lazily, creates architecture only, and explicitly sets ``weights=None``
so it never downloads or loads pretrained weights or project checkpoints.
"""

from dataclasses import dataclass
from types import MappingProxyType
from typing import Literal, Mapping


ModelMode = Literal["comparison", "fine_tuning"]
EXPECTED_CLASS_COUNT = 9
MODEL_INPUT_SHAPE = (224, 224, 3)
DROPOUT_RATE = 0.30
AUGMENTATION_SPEC = (
    ("RandomFlip", {"mode": "horizontal"}),
    ("RandomRotation", {"factor": 0.08}),
    (
        "RandomZoom",
        {"height_factor": (-0.10, 0.10), "width_factor": (-0.10, 0.10)},
    ),
    ("RandomContrast", {"factor": 0.10}),
)


@dataclass(frozen=True, slots=True)
class ModelConfiguration:
    """Notebook-supported architecture and model-head metadata."""

    architecture_id: str
    display_name: str
    model_name: str
    backbone_layer_name: str
    input_shape: tuple[int, int, int]
    num_classes: int
    include_top: bool
    original_weight_source: str
    factory_weights: None
    preprocessing: str
    include_preprocessing: bool | None
    pooling: str
    dropout_rate: float
    dense_units: int
    dense_activation: str
    comparison_backbone_trainable: bool
    fine_tuning_boundary: str | None = None
    expected_boundary_index: int | None = None
    freeze_batch_normalization: bool = True
    fine_tuning_head_name_note: str | None = None


def _config(
    architecture_id: str,
    display_name: str,
    model_name: str,
    backbone_layer_name: str,
    preprocessing: str,
    include_preprocessing: bool | None = None,
    fine_tuning_boundary: str | None = None,
    expected_boundary_index: int | None = None,
    fine_tuning_head_name_note: str | None = None,
) -> ModelConfiguration:
    return ModelConfiguration(
        architecture_id=architecture_id,
        display_name=display_name,
        model_name=model_name,
        backbone_layer_name=backbone_layer_name,
        input_shape=MODEL_INPUT_SHAPE,
        num_classes=EXPECTED_CLASS_COUNT,
        include_top=False,
        original_weight_source="imagenet",
        factory_weights=None,
        preprocessing=preprocessing,
        include_preprocessing=include_preprocessing,
        pooling="GlobalAveragePooling2D",
        dropout_rate=DROPOUT_RATE,
        dense_units=EXPECTED_CLASS_COUNT,
        dense_activation="softmax",
        comparison_backbone_trainable=False,
        fine_tuning_boundary=fine_tuning_boundary,
        expected_boundary_index=expected_boundary_index,
        freeze_batch_normalization=True,
        fine_tuning_head_name_note=fine_tuning_head_name_note,
    )


_COMPARISON_CONFIGS = {
    "efficientnetb0": _config(
        "efficientnetb0",
        "EfficientNetB0",
        "EcoSort_EfficientNetB0",
        "efficientnetb0",
        "EfficientNet application preprocessing; exact include_preprocessing "
        "setting is unresolved in the notebook.",
        include_preprocessing=None,
        fine_tuning_boundary="block7a_expand_conv",
        fine_tuning_head_name_note=(
            "The comparison builder relies on the Keras Dense default name; "
            "fine-tuning cells reference both 'dense' and 'predictions'."
        ),
    ),
    "mobilenetv3large": _config(
        "mobilenetv3large",
        "MobileNetV3Large",
        "EcoSort_MobileNetV3Large",
        "MobileNetV3Large",
        "MobileNetV3 application preprocessing included in the backbone.",
        include_preprocessing=True,
        fine_tuning_boundary="expanded_conv_14_expand",
        expected_boundary_index=169,
    ),
    "densenet121": _config(
        "densenet121",
        "DenseNet121",
        "EcoSort_DenseNet121",
        "densenet121",
        "DenseNet preprocess_input Lambda layer before the backbone.",
    ),
    "resnet50v2": _config(
        "resnet50v2",
        "ResNet50V2",
        "EcoSort_ResNet50V2",
        "resnet50v2",
        "Embedded Rescaling(scale=1/127.5, offset=-1) before the backbone.",
    ),
    "mobilenetv3small": _config(
        "mobilenetv3small",
        "MobileNetV3Small",
        "EcoSort_MobileNetV3Small",
        "MobileNetV3Small",
        "MobileNetV3 application preprocessing included in the backbone.",
        include_preprocessing=True,
    ),
}

MODEL_CONFIGURATIONS: Mapping[str, Mapping[str, ModelConfiguration]] = MappingProxyType(
    {
        "comparison": MappingProxyType(dict(_COMPARISON_CONFIGS)),
        "fine_tuning": MappingProxyType(
            {
                architecture: config
                for architecture, config in _COMPARISON_CONFIGS.items()
                if config.fine_tuning_boundary is not None
            }
        ),
    }
)


def get_model_configuration(
    architecture: str, mode: str = "comparison"
) -> ModelConfiguration:
    """Return verified metadata without importing TensorFlow or building a model."""

    architecture_id = _canonical_architecture(architecture)
    mode_key = mode.strip().casefold() if isinstance(mode, str) else ""
    if mode_key not in MODEL_CONFIGURATIONS:
        raise ValueError(f"Unknown model mode: {mode!r}")
    try:
        return MODEL_CONFIGURATIONS[mode_key][architecture_id]
    except KeyError as exc:
        raise ValueError(
            f"Unsupported architecture {architecture!r} for mode {mode_key!r}"
        ) from exc


def build_model(
    architecture: str,
    *,
    mode: str = "comparison",
    num_classes: int = EXPECTED_CLASS_COUNT,
    efficientnet_include_preprocessing: bool | None = None,
):
    """Build a fresh, uncompiled model without loading weights or checkpoints.

    EfficientNetB0's ``include_preprocessing`` setting was omitted in the
    notebook and must therefore be chosen explicitly by the caller. When
    ``False`` is selected, callers are responsible for supplying inputs with
    the matching preprocessing; this factory does not invent a scale step.
    """

    if num_classes != EXPECTED_CLASS_COUNT:
        raise ValueError(
            f"This study has exactly {EXPECTED_CLASS_COUNT} classes; got {num_classes!r}"
        )
    config = get_model_configuration(architecture, mode)
    architecture_id = config.architecture_id

    if architecture_id == "efficientnetb0":
        if efficientnet_include_preprocessing is None:
            raise ValueError(
                "EfficientNetB0 include_preprocessing is unresolved; "
                "pass efficientnet_include_preprocessing=True or False explicitly"
            )
        if not isinstance(efficientnet_include_preprocessing, bool):
            raise TypeError("efficientnet_include_preprocessing must be bool")
    elif efficientnet_include_preprocessing is not None:
        raise ValueError(
            "efficientnet_include_preprocessing applies only to EfficientNetB0"
        )

    tf = _require_tensorflow()
    backbone = _build_backbone(
        tf,
        config,
        efficientnet_include_preprocessing=efficientnet_include_preprocessing,
    )

    augmentation = _build_augmentation(tf)
    inputs = tf.keras.Input(shape=config.input_shape)
    x = augmentation(inputs)

    if architecture_id == "resnet50v2":
        x = tf.keras.layers.Rescaling(
            scale=1.0 / 127.5,
            offset=-1.0,
            name="resnet_preprocessing",
        )(x)
    elif architecture_id == "densenet121":
        x = tf.keras.layers.Lambda(
            tf.keras.applications.densenet.preprocess_input,
            name="densenet_preprocessing",
        )(x)

    x = backbone(x, training=False)
    x = tf.keras.layers.GlobalAveragePooling2D()(x)
    x = tf.keras.layers.Dropout(config.dropout_rate)(x)
    outputs = tf.keras.layers.Dense(
        config.dense_units,
        activation=config.dense_activation,
    )(x)
    model = tf.keras.Model(inputs=inputs, outputs=outputs, name=config.model_name)

    if mode.casefold() == "comparison":
        backbone.trainable = config.comparison_backbone_trainable
    else:
        _configure_fine_tuning(tf, backbone, config)

    return model


def _build_backbone(tf, config: ModelConfiguration, *, efficientnet_include_preprocessing):
    common = {
        "include_top": config.include_top,
        # Explicit None prevents network downloads and all pretrained weight loading.
        "weights": config.factory_weights,
        "input_shape": config.input_shape,
    }
    if config.architecture_id == "efficientnetb0":
        return tf.keras.applications.EfficientNetB0(
            **common,
            include_preprocessing=efficientnet_include_preprocessing,
        )
    if config.architecture_id == "mobilenetv3large":
        return tf.keras.applications.MobileNetV3Large(
            **common, include_preprocessing=True
        )
    if config.architecture_id == "mobilenetv3small":
        return tf.keras.applications.MobileNetV3Small(
            **common, include_preprocessing=True
        )
    if config.architecture_id == "densenet121":
        return tf.keras.applications.DenseNet121(**common)
    if config.architecture_id == "resnet50v2":
        return tf.keras.applications.ResNet50V2(**common)
    raise ValueError(f"Unsupported architecture: {config.architecture_id!r}")


def _build_augmentation(tf):
    layers = []
    for layer_name, parameters in AUGMENTATION_SPEC:
        layer_class = getattr(tf.keras.layers, layer_name)
        layers.append(layer_class(**parameters))
    return tf.keras.Sequential(layers, name="training_augmentation")


def _configure_fine_tuning(tf, backbone, config: ModelConfiguration) -> None:
    if config.fine_tuning_boundary is None:
        raise ValueError(f"No fine-tuning configuration for {config.architecture_id}")

    layer_names = [layer.name for layer in backbone.layers]
    if config.fine_tuning_boundary not in layer_names:
        raise ValueError(
            f"Fine-tuning boundary {config.fine_tuning_boundary!r} "
            f"not found in {config.architecture_id}"
        )
    boundary_index = layer_names.index(config.fine_tuning_boundary)
    if (
        config.expected_boundary_index is not None
        and boundary_index != config.expected_boundary_index
    ):
        raise ValueError(
            f"Expected boundary index {config.expected_boundary_index} for "
            f"{config.architecture_id}, got {boundary_index}; check TensorFlow/Keras version"
        )

    backbone.trainable = True
    for index, layer in enumerate(backbone.layers):
        layer.trainable = index >= boundary_index
        if config.freeze_batch_normalization and isinstance(
            layer, tf.keras.layers.BatchNormalization
        ):
            layer.trainable = False


def _canonical_architecture(architecture: str) -> str:
    if not isinstance(architecture, str):
        raise TypeError("architecture must be a string")
    return "".join(character for character in architecture.casefold() if character.isalnum())


def _require_tensorflow():
    try:
        import tensorflow as tf
    except ModuleNotFoundError as exc:
        raise ImportError(
            "Model construction requires TensorFlow; install the study's "
            "pinned TensorFlow dependency before runtime use."
        ) from exc
    return tf
