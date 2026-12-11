"""Synthetic-only tests for the Improvement Study data boundary."""

import unittest

from ecosort_improvement.data.records import DataRecord, DatasetSplit
from ecosort_improvement.data.validation import validate_dataset_split


CLASSES = ("Cardboard", "Glass")


def record(sample_id: str, partition: str, *, label: str = "Cardboard", path: str | None = None):
    return DataRecord(
        image_path=path if path is not None else f"synthetic/{sample_id}.jpg",
        label=label,
        sample_id=sample_id,
        partition=partition,
    )


class DatasetValidationTests(unittest.TestCase):
    def validate_small(self, split: DatasetSplit) -> None:
        validate_dataset_split(
            split,
            CLASSES,
            expected_training_count=2,
            expected_validation_count=1,
        )

    def test_accepts_valid_synthetic_split(self) -> None:
        split = DatasetSplit(
            training_records=(record("train-1", "train"), record("train-2", "train", label="Glass")),
            validation_records=(record("validation-1", "validation", label="Glass"),),
        )
        self.validate_small(split)

    def test_rejects_wrong_partition_counts(self) -> None:
        split = DatasetSplit(
            training_records=(record("train-1", "train"),),
            validation_records=(record("validation-1", "validation"),),
        )
        with self.assertRaisesRegex(ValueError, "expected 2 training records"):
            self.validate_small(split)

    def test_rejects_duplicate_sample_identifiers(self) -> None:
        split = DatasetSplit(
            training_records=(record("same", "train"), record("same", "train")),
            validation_records=(record("validation-1", "validation"),),
        )
        with self.assertRaisesRegex(ValueError, "duplicate sample identifier"):
            self.validate_small(split)

    def test_rejects_train_validation_identifier_overlap(self) -> None:
        split = DatasetSplit(
            training_records=(record("shared", "train"), record("train-2", "train")),
            validation_records=(record("shared", "validation"),),
        )
        with self.assertRaisesRegex(ValueError, "duplicate sample identifier"):
            self.validate_small(split)

    def test_rejects_train_validation_path_overlap(self) -> None:
        split = DatasetSplit(
            training_records=(record("train-1", "train", path="images/a.jpg"), record("train-2", "train")),
            validation_records=(record("validation-1", "validation", path="images\\a.jpg"),),
        )
        with self.assertRaisesRegex(ValueError, "duplicate image path"):
            self.validate_small(split)

    def test_rejects_unknown_label(self) -> None:
        split = DatasetSplit(
            training_records=(record("train-1", "train", label="Unknown"), record("train-2", "train")),
            validation_records=(record("validation-1", "validation"),),
        )
        with self.assertRaisesRegex(ValueError, "unrecognized class label"):
            self.validate_small(split)

    def test_rejects_legacy_test_partition(self) -> None:
        split = DatasetSplit(
            training_records=(record("train-1", "train"), record("train-2", "train")),
            validation_records=(record("validation-1", "legacy_test"),),
        )
        with self.assertRaisesRegex(ValueError, "expected 'validation'"):
            self.validate_small(split)


if __name__ == "__main__":
    unittest.main()
