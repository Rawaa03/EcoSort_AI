"""Synthetic-only tests for DL preprocessing policies and record datasets."""

import importlib.util
import unittest

import numpy as np

from ecosort_improvement.data.records import DataRecord, DatasetSplit
from ecosort_improvement.deep_learning.datasets import (
    build_train_validation_datasets,
    encode_record_labels,
)
from ecosort_improvement.deep_learning.preprocessing import (
    ARCHITECTURE_POLICIES,
    RESIZE_PROFILES,
    get_architecture_policy,
    get_resize_profile,
    preprocess_rgb_tensor,
)


TENSORFLOW_AVAILABLE = importlib.util.find_spec("tensorflow") is not None
TEST_CLASSES = ("Plastic", "Cardboard")


def synthetic_record(sample_id: str, label: str, partition: str) -> DataRecord:
    """Create path metadata only; no image file is opened or required."""

    return DataRecord(
        image_path=f"synthetic/{sample_id}.jpg",
        label=label,
        sample_id=sample_id,
        partition=partition,
    )


class DeepLearningDataTests(unittest.TestCase):
    def test_verified_architecture_policies_exist(self) -> None:
        expected = {
            "efficientnetb0",
            "resnet50v2",
            "densenet121",
            "mobilenetv3large",
            "mobilenetv3small",
        }
        self.assertEqual(set(ARCHITECTURE_POLICIES), expected)
        self.assertIn("1/127.5", get_architecture_policy("ResNet50V2").model_preprocessing)
        self.assertIn("densenet.preprocess_input", get_architecture_policy("DenseNet121").model_preprocessing)
        self.assertEqual(
            get_architecture_policy("MobileNetV3Large").dataset_input_range,
            (0.0, 255.0),
        )

    def test_resize_profiles_preserve_the_two_verified_notebook_paths(self) -> None:
        comparison = get_resize_profile("dl2_comparison")
        recovery = get_resize_profile("mobilenetv3_recovery")
        self.assertEqual(comparison.method, "bilinear")
        self.assertTrue(comparison.antialias)
        self.assertFalse(comparison.mobile_application_preprocess)
        self.assertEqual(recovery.method, "bilinear")
        self.assertFalse(recovery.antialias)
        self.assertTrue(recovery.mobile_application_preprocess)

    def test_encode_labels_preserves_supplied_class_order(self) -> None:
        records = (
            synthetic_record("a", "Cardboard", "train"),
            synthetic_record("b", "Plastic", "train"),
        )
        encoded = encode_record_labels(records, TEST_CLASSES)
        np.testing.assert_array_equal(encoded, np.array([1, 0], dtype=np.int32))

    def test_pair_builder_rejects_forbidden_partition_before_tensorflow_use(self) -> None:
        split = DatasetSplit(
            training_records=(synthetic_record("train", "Plastic", "train"),),
            validation_records=(synthetic_record("forbidden", "Cardboard", "legacy_test"),),
        )
        with self.assertRaisesRegex(ValueError, "expected 'validation'"):
            build_train_validation_datasets(
                split,
                TEST_CLASSES,
                "MobileNetV3Large",
                expected_training_count=1,
                expected_validation_count=1,
            )

    @unittest.skipUnless(TENSORFLOW_AVAILABLE, "TensorFlow is not installed")
    def test_preprocessing_preserves_rgb_float_range_and_dimensions(self) -> None:
        import tensorflow as tf

        image = tf.zeros((40, 25, 3), dtype=tf.uint8)
        processed = preprocess_rgb_tensor(image, "EfficientNetB0", "dl2_comparison")
        self.assertEqual(tuple(processed.shape), (224, 224, 3))
        self.assertEqual(processed.dtype, tf.float32)
        self.assertGreaterEqual(float(tf.reduce_min(processed)), 0.0)
        self.assertLessEqual(float(tf.reduce_max(processed)), 255.0)

    @unittest.skipUnless(TENSORFLOW_AVAILABLE, "TensorFlow is not installed")
    def test_training_transform_is_supported_only_on_training_builder(self) -> None:
        import inspect

        from ecosort_improvement.deep_learning.datasets import (
            build_training_dataset,
            build_validation_dataset,
        )

        self.assertIn("training_augmentation", inspect.signature(build_training_dataset).parameters)
        self.assertNotIn("training_augmentation", inspect.signature(build_validation_dataset).parameters)


if __name__ == "__main__":
    unittest.main()
