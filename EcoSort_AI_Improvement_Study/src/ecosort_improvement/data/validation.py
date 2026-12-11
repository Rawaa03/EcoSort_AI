"""Validation helpers for caller-supplied development and validation records.

This module deliberately has no dataset paths and performs no filesystem I/O.
"""

import posixpath
from collections.abc import Sequence
from pathlib import Path

from .records import DataRecord, DatasetSplit


EXPECTED_TRAINING_COUNT = 3040
EXPECTED_VALIDATION_COUNT = 761
TRAIN_PARTITION = "train"
VALIDATION_PARTITION = "validation"


def _normalized_path_key(image_path: object) -> str:
    """Normalize separators and dot segments without touching the filesystem."""

    raw_path = str(image_path).strip().replace("\\", "/")
    return posixpath.normpath(raw_path).casefold()


def validate_dataset_split(
    split: DatasetSplit,
    class_names: Sequence[str],
    *,
    expected_training_count: int = EXPECTED_TRAINING_COUNT,
    expected_validation_count: int = EXPECTED_VALIDATION_COUNT,
) -> None:
    """Raise ``ValueError`` unless records satisfy the study data boundary.

    Counts are configurable for small synthetic tests; production defaults
    enforce the approved 3,040/761 development and validation sizes.
    No global paths, manifests, or image files are accessed.
    """

    if not isinstance(split, DatasetSplit):
        raise TypeError("split must be a DatasetSplit instance")
    if not class_names or any(not isinstance(name, str) or not name for name in class_names):
        raise ValueError("class_names must contain non-empty strings")

    errors: list[str] = []
    training = tuple(split.training_records)
    validation = tuple(split.validation_records)

    if len(training) != expected_training_count:
        errors.append(
            f"expected {expected_training_count} training records, got {len(training)}"
        )
    if len(validation) != expected_validation_count:
        errors.append(
            f"expected {expected_validation_count} validation records, got {len(validation)}"
        )

    allowed_labels = set(class_names)
    all_ids: dict[str, str] = {}
    all_paths: dict[str, str] = {}
    training_ids: set[str] = set()
    validation_ids: set[str] = set()
    training_paths: set[str] = set()
    validation_paths: set[str] = set()

    for partition_records, expected_partition in (
        (training, TRAIN_PARTITION),
        (validation, VALIDATION_PARTITION),
    ):
        for position, record in enumerate(partition_records):
            location = f"{expected_partition}[{position}]"
            if not isinstance(record, DataRecord):
                errors.append(f"{location} is not a DataRecord")
                continue

            if not isinstance(record.label, str) or record.label not in allowed_labels:
                errors.append(f"{location} has an unrecognized class label: {record.label!r}")

            if not isinstance(record.sample_id, str) or not record.sample_id.strip():
                errors.append(f"{location} has an empty or invalid sample identifier")
            else:
                sample_id = record.sample_id.strip()
                if sample_id in all_ids:
                    errors.append(
                        f"duplicate sample identifier {sample_id!r} in "
                        f"{all_ids[sample_id]} and {location}"
                    )
                else:
                    all_ids[sample_id] = location
                (training_ids if expected_partition == TRAIN_PARTITION else validation_ids).add(
                    sample_id
                )

            if not isinstance(record.image_path, (str, Path)) or not str(record.image_path).strip():
                errors.append(f"{location} has an empty or invalid image path")
            else:
                path_key = _normalized_path_key(record.image_path)
                if path_key in all_paths:
                    errors.append(
                        f"duplicate image path in {all_paths[path_key]} and {location}"
                    )
                else:
                    all_paths[path_key] = location
                (training_paths if expected_partition == TRAIN_PARTITION else validation_paths).add(
                    path_key
                )

            if not isinstance(record.partition, str) or record.partition.strip().casefold() != expected_partition:
                errors.append(
                    f"{location} has partition {record.partition!r}; "
                    f"expected {expected_partition!r}"
                )

    overlapping_ids = training_ids & validation_ids
    if overlapping_ids:
        errors.append(f"training/validation sample ID overlap: {sorted(overlapping_ids)!r}")
    overlapping_paths = training_paths & validation_paths
    if overlapping_paths:
        errors.append("training/validation image path overlap")

    if errors:
        raise ValueError("Dataset split validation failed:\n- " + "\n- ".join(errors))
