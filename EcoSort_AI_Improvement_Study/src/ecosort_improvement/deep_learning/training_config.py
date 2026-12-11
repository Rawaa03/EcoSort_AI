"""Notebook-derived fine-tuning configuration metadata.

This module contains descriptions only. It deliberately has no TensorFlow
dependency and does not create or compile models, access data, or load weights.
Unknown values are represented by ``None`` and named in ``unresolved_fields``.
"""

from dataclasses import dataclass
from types import MappingProxyType
from typing import Literal, Mapping


RunStatus = Literal["valid", "invalid_for_final_comparison"]


@dataclass(frozen=True, slots=True)
class CallbackConfiguration:
    """A callback name and only the keyword arguments explicit in source."""

    name: str
    parameters: tuple[tuple[str, object], ...] = ()


@dataclass(frozen=True, slots=True)
class AugmentationConfiguration:
    """Where image augmentation is applied in a training run."""

    embedded_model: bool | None
    external_training_pipeline: bool | None
    validation_augmented: bool | None
    description: str


@dataclass(frozen=True, slots=True)
class RecoveryConfiguration:
    """Documented continuation of an interrupted corrected MobileNet run."""

    source_epochs_completed: int | None
    initial_epoch: int | None
    maximum_epochs: int | None
    remaining_epochs: int | None
    learning_rate: float | None
    callbacks: tuple[CallbackConfiguration, ...]
    unresolved_fields: tuple[str, ...] = ()


@dataclass(frozen=True, slots=True)
class FineTuningConfiguration:
    """Source-supported fine-tuning settings for one distinct run."""

    configuration_id: str
    architecture: str
    status: RunStatus
    optimizer: str | None
    learning_rate: float | None
    loss: str | None
    metrics: tuple[str, ...] | None
    batch_size: int | None
    maximum_epochs: int | None
    callbacks: tuple[CallbackConfiguration, ...]
    class_weighting: str
    unfreezing_boundary: str | None
    unfreezing_strategy: str | None
    batch_normalization_trainable: bool | None
    augmentation: AugmentationConfiguration
    shuffle_seed: int | None
    global_random_seed: int | None
    initial_epoch: int | None
    recovery: RecoveryConfiguration | None
    unresolved_fields: tuple[str, ...]
    source_references: tuple[str, ...]


EFFICIENTNETB0 = FineTuningConfiguration(
    configuration_id="efficientnetb0_finetuning",
    architecture="EfficientNetB0",
    status="valid",
    optimizer="Adam",
    learning_rate=1e-5,
    loss="SparseCategoricalCrossentropy",
    metrics=("accuracy",),
    # The plan in cell 141 suggests batch 16, but the executed fit uses an
    # existing train_dataset and neither its construction nor batch size is
    # established by the allowed fine-tuning source/metadata.
    batch_size=None,
    maximum_epochs=10,
    callbacks=(
        CallbackConfiguration(
            "EarlyStopping",
            (
                ("monitor", "val_loss"),
                ("patience", 3),
                ("restore_best_weights", True),
                ("verbose", 1),
            ),
        ),
        CallbackConfiguration(
            "ModelCheckpoint",
            (
                ("monitor", "val_loss"),
                ("save_best_only", True),
                ("save_weights_only", False),
                ("verbose", 1),
            ),
        ),
    ),
    class_weighting="not_provided_to_model.fit",
    unfreezing_boundary="block7a_expand_conv",
    unfreezing_strategy=(
        "Unfreeze backbone from boundary index onward; freeze every "
        "BatchNormalization layer; keep the classification head trainable."
    ),
    batch_normalization_trainable=False,
    augmentation=AugmentationConfiguration(
        embedded_model=True,
        external_training_pipeline=False,
        validation_augmented=False,
        description=(
            "Fine-tuning uses the restored model and supplied train_dataset; "
            "no external augmentation is passed in the fit cell. Model-graph "
            "augmentation is inherited from the model configuration."
        ),
    ),
    shuffle_seed=None,
    global_random_seed=None,
    initial_epoch=None,
    recovery=None,
    unresolved_fields=(
        "batch_size of the pre-existing train_dataset/validation_dataset",
        "random seeds for the EfficientNet fine-tuning run",
        "initial_epoch (omitted in the fit call; no default is asserted here)",
        "temporary ModelCheckpoint filepath value",
        "EarlyStopping mode and min_delta (not specified in the source call)",
        "ModelCheckpoint mode (not specified in the source call)",
        "runtime TensorFlow/Keras version",
    ),
    source_references=(
        "Notebook cell 153 lines 90-110, 139-143, 161-174, 187-193",
        "Notebook cell 153 lines 92-101 (unfreeze boundary and BatchNorm)",
        "Notebook cell 148 (boundary validation and trainable head)",
        "Notebook cell 141 lines 47-65 is a proposed protocol, not proof of "
        "the batch size used by the executed fit",
    ),
)


MOBILENETV3LARGE_CORRECTED = FineTuningConfiguration(
    configuration_id="mobilenetv3large_corrected_single_augmentation",
    architecture="MobileNetV3Large",
    status="valid",
    optimizer="Adam",
    learning_rate=1e-5,
    loss="SparseCategoricalCrossentropy",
    metrics=("accuracy",),
    batch_size=16,
    maximum_epochs=10,
    callbacks=(
        CallbackConfiguration(
            "ModelCheckpoint",
            (
                ("monitor", "val_loss"),
                ("mode", "min"),
                ("save_best_only", True),
                ("save_weights_only", False),
                ("verbose", 1),
            ),
        ),
        CallbackConfiguration(
            "EarlyStopping",
            (
                ("monitor", "val_loss"),
                ("mode", "min"),
                ("patience", 3),
                ("restore_best_weights", True),
                ("verbose", 1),
            ),
        ),
        CallbackConfiguration("CSVLogger", (("append", False),)),
        CallbackConfiguration("TerminateOnNaN"),
    ),
    class_weighting="not_provided_to_model.fit",
    unfreezing_boundary="expanded_conv_14_expand",
    unfreezing_strategy=(
        "Unfreeze backbone from index 169 onward; freeze earlier layers and "
        "all BatchNormalization layers; keep the GAP, dropout and dense head "
        "trainable."
    ),
    batch_normalization_trainable=False,
    augmentation=AugmentationConfiguration(
        embedded_model=True,
        external_training_pipeline=False,
        validation_augmented=False,
        description=(
            "Corrected run applies augmentation inside the model during "
            "training only; the data pipeline applies preprocessing but no "
            "external augmentation. Validation is not augmented."
        ),
    ),
    shuffle_seed=42,
    global_random_seed=None,
    initial_epoch=None,
    recovery=RecoveryConfiguration(
        source_epochs_completed=6,
        initial_epoch=6,
        maximum_epochs=10,
        remaining_epochs=4,
        learning_rate=1e-5,
        callbacks=(
            CallbackConfiguration(
                "ModelCheckpoint",
                (
                    ("monitor", "val_loss"),
                    ("mode", "min"),
                    ("save_best_only", True),
                    ("initial_value_threshold", 0.515087),
                    ("verbose", 1),
                ),
            ),
            CallbackConfiguration(
                "EarlyStopping",
                (
                    ("monitor", "val_loss"),
                    ("mode", "min"),
                    ("patience", 3),
                    ("restore_best_weights", True),
                    ("verbose", 1),
                ),
            ),
            CallbackConfiguration("CSVLogger"),
            CallbackConfiguration("TerminateOnNaN"),
        ),
        unresolved_fields=(
            "ModelCheckpoint save_weights_only setting in recovery call",
            "CSVLogger append setting in recovery call",
            "global/model/augmentation random seed",
        ),
    ),
    unresolved_fields=(
        "global/model/augmentation random seed",
        "number of epochs actually completed in the initial corrected run "
        "before recovery (six source epochs are recorded for the recovery)",
        "initial_epoch for the initial corrected fit (not passed explicitly)",
        "run-specific checkpoint and CSVLogger file paths",
    ),
    source_references=(
        "Notebook cell 161 lines 55-61, 342-365, 407-445, 462-468",
        "Notebook cells 167 lines 5-8 and 17-42 (verified unfreezing/compile)",
        "Notebook cell 173 lines 1-35 and cell 174 lines 29-59, 72-89, 95-117",
        "Notebook cell 176 lines 9-15 (fit call)",
        "Notebook cells 182 lines 21-57 and 183 lines 1-23, 32-39 (recovery)",
        "Metadata deep_learning/fine_tuning/mobilenetv3large/"
        "corrected_single_augmentation_20261205_082012/run_configuration.json",
        "Metadata deep_learning/fine_tuning/mobilenetv3large/"
        "corrected_single_augmentation_20261205_082012/resumed_20261205_084954/"
        "resume_configuration.json",
    ),
)


MOBILENETV3LARGE_DOUBLE_AUGMENTATION = FineTuningConfiguration(
    configuration_id="mobilenetv3large_double_augmentation_invalid",
    architecture="MobileNetV3Large",
    status="invalid_for_final_comparison",
    optimizer="Adam",
    learning_rate=1e-5,
    loss="SparseCategoricalCrossentropy",
    metrics=("accuracy",),
    batch_size=16,
    maximum_epochs=10,
    callbacks=(
        CallbackConfiguration(
            "ModelCheckpoint",
            (
                ("monitor", "val_loss"),
                ("mode", "min"),
                ("save_best_only", True),
                ("save_weights_only", False),
                ("verbose", 1),
            ),
        ),
        CallbackConfiguration(
            "EarlyStopping",
            (
                ("monitor", "val_loss"),
                ("mode", "min"),
                ("patience", 3),
                ("restore_best_weights", True),
                ("verbose", 1),
            ),
        ),
    ),
    class_weighting="not_provided_to_model.fit",
    unfreezing_boundary="expanded_conv_14_expand",
    unfreezing_strategy=(
        "The preliminary attempt used the same late-backbone boundary and "
        "BatchNormalization freeze policy documented for this MobileNet run."
    ),
    batch_normalization_trainable=False,
    augmentation=AugmentationConfiguration(
        embedded_model=True,
        external_training_pipeline=True,
        validation_augmented=False,
        description=(
            "INVALID: the source pipeline applies data_augmentation externally "
            "while the loaded model already contains training_augmentation. "
            "Kept separate from the corrected run and excluded from final "
            "comparison."
        ),
    ),
    shuffle_seed=42,
    global_random_seed=None,
    initial_epoch=None,
    recovery=None,
    unresolved_fields=(
        "exact outcome/epoch count of this preliminary attempt is not encoded "
        "as configuration metadata",
        "global/model/augmentation random seed",
        "initial_epoch for the preliminary fit (not passed explicitly)",
        "run-specific checkpoint and CSVLogger file paths",
    ),
    source_references=(
        "Notebook cell 165 lines 9-12, 26-54, 78-87 (external augmentation and seed)",
        "Notebook cell 167 lines 5-42 (fine-tuning boundary and compile)",
        "Notebook cell 169 lines 33-86 (callback/run setup)",
        "Notebook cell 172 lines 2-19 (embedded and external augmentation audit)",
        "Notebook cell 173 lines 1-3 records the correction: remove external augmentation",
    ),
)


FINE_TUNING_CONFIGURATIONS: Mapping[str, FineTuningConfiguration] = (
    MappingProxyType(
        {
            EFFICIENTNETB0.configuration_id: EFFICIENTNETB0,
            MOBILENETV3LARGE_CORRECTED.configuration_id: MOBILENETV3LARGE_CORRECTED,
        }
    )
)

INVALID_COMPARISON_CONFIGURATIONS: Mapping[str, FineTuningConfiguration] = (
    MappingProxyType(
        {
            MOBILENETV3LARGE_DOUBLE_AUGMENTATION.configuration_id:
            MOBILENETV3LARGE_DOUBLE_AUGMENTATION,
        }
    )
)


def get_fine_tuning_configuration(configuration_id: str) -> FineTuningConfiguration:
    """Return one approved configuration; invalid attempts are not selectable."""

    if not isinstance(configuration_id, str):
        raise TypeError("configuration_id must be a string")
    try:
        return FINE_TUNING_CONFIGURATIONS[configuration_id]
    except KeyError as exc:
        if configuration_id in INVALID_COMPARISON_CONFIGURATIONS:
            raise ValueError(
                f"Configuration {configuration_id!r} is invalid for final comparison"
            ) from exc
        raise ValueError(f"Unknown fine-tuning configuration: {configuration_id!r}") from exc


def get_invalid_attempt_configuration(configuration_id: str) -> FineTuningConfiguration:
    """Return a documented invalid attempt for audit/reporting only."""

    if not isinstance(configuration_id, str):
        raise TypeError("configuration_id must be a string")
    try:
        return INVALID_COMPARISON_CONFIGURATIONS[configuration_id]
    except KeyError as exc:
        raise ValueError(f"Unknown invalid-attempt configuration: {configuration_id!r}") from exc
