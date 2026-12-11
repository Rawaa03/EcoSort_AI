"""Separate TensorFlow datasets from explicitly supplied train/validation records."""

from collections.abc import Sequence

import numpy as np

from ecosort_improvement.data.records import DataRecord, DatasetSplit
from ecosort_improvement.data.validation import (
    EXPECTED_TRAINING_COUNT,
    EXPECTED_VALIDATION_COUNT,
    validate_dataset_split,
)
from .preprocessing import preprocess_image_path


DEFAULT_BATCH_SIZE = 16
DEFAULT_SHUFFLE_SEED = 42


def encode_record_labels(
    records: Sequence[DataRecord], class_order: Sequence[str]
) -> np.ndarray:
    """Map record labels to int32 indices in the caller-provided class order."""

    _validate_class_order(class_order)
    class_to_index = {name: index for index, name in enumerate(class_order)}
    encoded: list[int] = []
    for record in records:
        if not isinstance(record, DataRecord):
            raise TypeError("records must contain only DataRecord instances")
        try:
            encoded.append(class_to_index[record.label])
        except KeyError as exc:
            raise ValueError(f"Unknown class label in record: {record.label!r}") from exc
    return np.asarray(encoded, dtype=np.int32)


def build_training_dataset(
    training_records: Sequence[DataRecord],
    class_order: Sequence[str],
    architecture: str,
    *,
    batch_size: int = DEFAULT_BATCH_SIZE,
    seed: int = DEFAULT_SHUFFLE_SEED,
    profile: str = "dl2_comparison",
    training_augmentation: object | None = None,
    expected_count: int = EXPECTED_TRAINING_COUNT,
):
    """Create a shuffled, batched training dataset from supplied records only.

    An optional Keras augmentation layer is applied only to training images.
    Leave it unset when using the notebook models that contain their own
    training-only augmentation layer, so augmentation is not duplicated.
    """

    _validate_positive_batch_size(batch_size)
    split = DatasetSplit(tuple(training_records), ())
    validate_dataset_split(
        split,
        class_order,
        expected_training_count=expected_count,
        expected_validation_count=0,
    )
    return _create_dataset(
        training_records,
        class_order,
        architecture,
        profile,
        batch_size,
        seed,
        shuffle=True,
        training_augmentation=training_augmentation,
    )


def build_validation_dataset(
    validation_records: Sequence[DataRecord],
    class_order: Sequence[str],
    architecture: str,
    *,
    batch_size: int = DEFAULT_BATCH_SIZE,
    profile: str = "dl2_comparison",
    expected_count: int = EXPECTED_VALIDATION_COUNT,
):
    """Create an unshuffled validation dataset with no augmentation option."""

    _validate_positive_batch_size(batch_size)
    split = DatasetSplit((), tuple(validation_records))
    validate_dataset_split(
        split,
        class_order,
        expected_training_count=0,
        expected_validation_count=expected_count,
    )
    return _create_dataset(
        validation_records,
        class_order,
        architecture,
        profile,
        batch_size,
        DEFAULT_SHUFFLE_SEED,
        shuffle=False,
        training_augmentation=None,
    )


def build_train_validation_datasets(
    split: DatasetSplit,
    class_order: Sequence[str],
    architecture: str,
    *,
    batch_size: int = DEFAULT_BATCH_SIZE,
    seed: int = DEFAULT_SHUFFLE_SEED,
    profile: str = "dl2_comparison",
    training_augmentation: object | None = None,
    expected_training_count: int = EXPECTED_TRAINING_COUNT,
    expected_validation_count: int = EXPECTED_VALIDATION_COUNT,
):
    """Validate split isolation, then return separate train and validation datasets."""

    _validate_positive_batch_size(batch_size)
    validate_dataset_split(
        split,
        class_order,
        expected_training_count=expected_training_count,
        expected_validation_count=expected_validation_count,
    )
    training_dataset = _create_dataset(
        split.training_records,
        class_order,
        architecture,
        profile,
        batch_size,
        seed,
        shuffle=True,
        training_augmentation=training_augmentation,
    )
    validation_dataset = _create_dataset(
        split.validation_records,
        class_order,
        architecture,
        profile,
        batch_size,
        seed,
        shuffle=False,
        training_augmentation=None,
    )
    return training_dataset, validation_dataset


def make_training_augmentation():
    """Create the notebook's RandomFlip/Rotation/Zoom/Contrast layer stack.

    Pass this object only as ``training_augmentation``. The validation builder
    intentionally has no augmentation parameter. For original model graphs
    with embedded augmentation, keep this unset to avoid applying it twice.
    """

    tf = _require_tensorflow()
    return tf.keras.Sequential(
        [
            tf.keras.layers.RandomFlip(mode="horizontal"),
            tf.keras.layers.RandomRotation(factor=0.08),
            tf.keras.layers.RandomZoom(
                height_factor=(-0.10, 0.10),
                width_factor=(-0.10, 0.10),
            ),
            tf.keras.layers.RandomContrast(factor=0.10),
        ],
        name="training_augmentation",
    )


def _create_dataset(
    records: Sequence[DataRecord],
    class_order: Sequence[str],
    architecture: str,
    profile: str,
    batch_size: int,
    seed: int,
    *,
    shuffle: bool,
    training_augmentation: object | None,
):
    tf = _require_tensorflow()
    paths = [str(record.image_path) for record in records]
    labels = encode_record_labels(records, class_order)
    dataset = tf.data.Dataset.from_tensor_slices((paths, labels))

    if shuffle:
        dataset = dataset.shuffle(
            buffer_size=len(paths),
            seed=seed,
            reshuffle_each_iteration=True,
        )

    def load_one(path, label):
        return preprocess_image_path(path, architecture, profile), label

    dataset = dataset.map(load_one, num_parallel_calls=tf.data.AUTOTUNE)
    if training_augmentation is not None:
        def augment_one(image, label):
            return training_augmentation(image, training=True), label

        dataset = dataset.map(augment_one, num_parallel_calls=tf.data.AUTOTUNE)

    return dataset.batch(batch_size).prefetch(tf.data.AUTOTUNE)


def _validate_class_order(class_order: Sequence[str]) -> None:
    if isinstance(class_order, (str, bytes)) or not class_order:
        raise ValueError("class_order must be a non-empty sequence of class names")
    if any(not isinstance(name, str) or not name for name in class_order):
        raise ValueError("class_order must contain non-empty strings")
    if len(set(class_order)) != len(class_order):
        raise ValueError("class_order must not contain duplicate labels")


def _validate_positive_batch_size(batch_size: int) -> None:
    if not isinstance(batch_size, int) or isinstance(batch_size, bool) or batch_size <= 0:
        raise ValueError("batch_size must be a positive integer")


def _require_tensorflow():
    try:
        import tensorflow as tf
    except ModuleNotFoundError as exc:
        raise ImportError(
            "Dataset construction requires TensorFlow; install the study's "
            "pinned TensorFlow dependency before runtime use."
        ) from exc
    return tf
