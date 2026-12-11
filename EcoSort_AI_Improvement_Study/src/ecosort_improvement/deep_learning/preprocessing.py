"""TensorFlow image decoding and architecture-aware DL input preparation.

TensorFlow is imported lazily so metadata and record validation remain usable
in environments where the optional deep-learning dependency is unavailable.
"""

from dataclasses import dataclass
from typing import Literal


IMAGE_SIZE = (224, 224)
RGB_CHANNELS = 3
PIXEL_RANGE = (0.0, 255.0)

Architecture = Literal[
    "efficientnetb0",
    "resnet50v2",
    "densenet121",
    "mobilenetv3large",
    "mobilenetv3small",
]
PipelineProfile = Literal["dl2_comparison", "mobilenetv3_recovery"]


@dataclass(frozen=True, slots=True)
class ResizeProfile:
    """Notebook-verified TensorFlow resize settings for a data workflow."""

    name: PipelineProfile
    method: str
    antialias: bool
    mobile_application_preprocess: bool


@dataclass(frozen=True, slots=True)
class ArchitecturePolicy:
    """Where the original notebook applies an architecture's normalization."""

    name: Architecture
    model_preprocessing: str
    dataset_input_range: tuple[float, float] = PIXEL_RANGE


RESIZE_PROFILES = {
    "dl2_comparison": ResizeProfile(
        name="dl2_comparison",
        method="bilinear",
        antialias=True,
        mobile_application_preprocess=False,
    ),
    "mobilenetv3_recovery": ResizeProfile(
        name="mobilenetv3_recovery",
        method="bilinear",
        antialias=False,
        mobile_application_preprocess=True,
    ),
}

ARCHITECTURE_POLICIES: dict[str, ArchitecturePolicy] = {
    "efficientnetb0": ArchitecturePolicy(
        "efficientnetb0",
        "The notebook passes raw float32 [0,255] data and does not add a dataset "
        "scale. EfficientNetB0 preprocessing internals depend on the Keras "
        "constructor default; include_preprocessing and the TensorFlow version "
        "are not pinned in the inspected source.",
    ),
    "resnet50v2": ArchitecturePolicy(
        "resnet50v2",
        "Raw float32 [0,255] enters the model; an embedded Rescaling layer uses "
        "scale=1/127.5 and offset=-1.",
    ),
    "densenet121": ArchitecturePolicy(
        "densenet121",
        "Raw float32 [0,255] enters the model; the model graph applies "
        "tf.keras.applications.densenet.preprocess_input.",
    ),
    "mobilenetv3large": ArchitecturePolicy(
        "mobilenetv3large",
        "Raw float32 [0,255] enters MobileNetV3Large with include_preprocessing=True; "
        "the corrected recovery data path also calls mobilenet_v3.preprocess_input.",
    ),
    "mobilenetv3small": ArchitecturePolicy(
        "mobilenetv3small",
        "Raw float32 [0,255] enters MobileNetV3Small with include_preprocessing=True.",
    ),
}


def get_resize_profile(profile: str) -> ResizeProfile:
    """Return a verified resize profile or reject an unknown workflow."""

    key = profile.strip().casefold() if isinstance(profile, str) else ""
    try:
        return RESIZE_PROFILES[key]
    except KeyError as exc:
        raise ValueError(f"Unsupported image pipeline profile: {profile!r}") from exc


def get_architecture_policy(architecture: str) -> ArchitecturePolicy:
    """Return the source-verified model-side preprocessing policy."""

    key = _canonical_architecture(architecture)
    try:
        return ARCHITECTURE_POLICIES[key]
    except KeyError as exc:
        supported = ", ".join(ARCHITECTURE_POLICIES)
        raise ValueError(
            f"Unsupported architecture {architecture!r}; supported: {supported}"
        ) from exc


def preprocess_rgb_tensor(
    rgb_image: object,
    architecture: str,
    profile: str = "dl2_comparison",
) -> object:
    """Resize a decoded RGB tensor to 224x224 float32, preserving [0,255].

    The comparison workflow used bilinear resize with antialiasing enabled.
    The corrected MobileNetV3 recovery workflow used TensorFlow's bilinear
    default with antialiasing disabled, then called the MobileNetV3 application
    preprocessing function. Architecture normalization otherwise stays in the
    same model graph locations as the notebook to prevent double scaling.
    """

    architecture_key = _canonical_architecture(architecture)
    get_architecture_policy(architecture_key)
    settings = get_resize_profile(profile)
    tf = _require_tensorflow()

    image = tf.image.resize(
        rgb_image,
        IMAGE_SIZE,
        method=settings.method,
        antialias=settings.antialias,
    )
    image = tf.cast(image, tf.float32)

    if settings.mobile_application_preprocess:
        if architecture_key != "mobilenetv3large":
            raise ValueError(
                "The mobilenetv3_recovery profile is verified only for MobileNetV3Large"
            )
        image = tf.keras.applications.mobilenet_v3.preprocess_input(image)

    return image


def preprocess_jpeg_bytes(
    encoded_image: object,
    architecture: str,
    profile: str = "dl2_comparison",
) -> object:
    """Decode JPEG bytes as RGB and apply the selected verified pipeline."""

    tf = _require_tensorflow()
    rgb_image = tf.io.decode_jpeg(encoded_image, channels=RGB_CHANNELS)
    return preprocess_rgb_tensor(rgb_image, architecture, profile)


def preprocess_image_path(
    image_path: object,
    architecture: str,
    profile: str = "dl2_comparison",
) -> object:
    """Read and preprocess one explicitly supplied image path."""

    tf = _require_tensorflow()
    encoded_image = tf.io.read_file(image_path)
    return preprocess_jpeg_bytes(encoded_image, architecture, profile)


def _canonical_architecture(architecture: str) -> str:
    if not isinstance(architecture, str):
        raise TypeError("architecture must be a string")
    return "".join(character for character in architecture.casefold() if character.isalnum())


def _require_tensorflow():
    try:
        import tensorflow as tf
    except ModuleNotFoundError as exc:
        raise ImportError(
            "Deep-learning data pipelines require TensorFlow; install the "
            "study's pinned TensorFlow dependency before runtime use."
        ) from exc
    return tf
