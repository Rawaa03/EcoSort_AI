"""Synthetic tests for fine-tuning metadata; no TensorFlow or data access."""

import builtins
import unittest
from unittest import mock

from ecosort_improvement.deep_learning.training_config import (
    EFFICIENTNETB0,
    INVALID_COMPARISON_CONFIGURATIONS,
    MOBILENETV3LARGE_CORRECTED,
    MOBILENETV3LARGE_DOUBLE_AUGMENTATION,
    get_fine_tuning_configuration,
    get_invalid_attempt_configuration,
)


class FineTuningConfigurationTests(unittest.TestCase):
    def test_two_approved_configurations_are_available(self) -> None:
        efficientnet = get_fine_tuning_configuration("efficientnetb0_finetuning")
        mobilenet = get_fine_tuning_configuration(
            "mobilenetv3large_corrected_single_augmentation"
        )
        self.assertEqual(efficientnet.architecture, "EfficientNetB0")
        self.assertEqual(mobilenet.architecture, "MobileNetV3Large")
        self.assertEqual(efficientnet.status, "valid")
        self.assertEqual(mobilenet.status, "valid")
        self.assertEqual(efficientnet.learning_rate, 1e-5)
        self.assertEqual(mobilenet.learning_rate, 1e-5)
        self.assertEqual(mobilenet.batch_size, 16)
        self.assertEqual(mobilenet.maximum_epochs, 10)

    def test_efficientnet_unverified_values_are_explicitly_unknown(self) -> None:
        self.assertIsNone(EFFICIENTNETB0.batch_size)
        self.assertIsNone(EFFICIENTNETB0.shuffle_seed)
        self.assertIsNone(EFFICIENTNETB0.global_random_seed)
        self.assertIn("batch_size", " ".join(EFFICIENTNETB0.unresolved_fields))

    def test_corrected_mobilenet_recovery_is_separate_and_documented(self) -> None:
        config = MOBILENETV3LARGE_CORRECTED
        self.assertEqual(config.augmentation.embedded_model, True)
        self.assertEqual(config.augmentation.external_training_pipeline, False)
        self.assertEqual(config.augmentation.validation_augmented, False)
        self.assertEqual(config.shuffle_seed, 42)
        self.assertEqual(config.unfreezing_boundary, "expanded_conv_14_expand")
        self.assertFalse(config.batch_normalization_trainable)
        self.assertEqual(config.recovery.initial_epoch, 6)
        self.assertEqual(config.recovery.maximum_epochs, 10)
        self.assertEqual(config.recovery.remaining_epochs, 4)
        self.assertEqual(
            dict(config.recovery.callbacks[0].parameters)["initial_value_threshold"],
            0.515087,
        )

    def test_double_augmentation_attempt_is_isolated_and_invalid(self) -> None:
        invalid = get_invalid_attempt_configuration(
            "mobilenetv3large_double_augmentation_invalid"
        )
        self.assertIs(invalid, MOBILENETV3LARGE_DOUBLE_AUGMENTATION)
        self.assertEqual(invalid.status, "invalid_for_final_comparison")
        self.assertTrue(invalid.augmentation.embedded_model)
        self.assertTrue(invalid.augmentation.external_training_pipeline)
        self.assertNotIn(invalid.configuration_id, {
            key for key, value in INVALID_COMPARISON_CONFIGURATIONS.items()
            if value.status == "valid"
        })
        with self.assertRaisesRegex(ValueError, "invalid for final comparison"):
            get_fine_tuning_configuration(invalid.configuration_id)

    def test_unknown_identifiers_are_rejected(self) -> None:
        with self.assertRaisesRegex(ValueError, "Unknown fine-tuning configuration"):
            get_fine_tuning_configuration("unknown-run")
        with self.assertRaisesRegex(ValueError, "Unknown invalid-attempt"):
            get_invalid_attempt_configuration("unknown-run")
        with self.assertRaises(TypeError):
            get_fine_tuning_configuration(None)

    def test_configuration_access_does_not_import_tensorflow(self) -> None:
        original_import = builtins.__import__

        def reject_tensorflow(name, *args, **kwargs):
            if name == "tensorflow" or name.startswith("tensorflow."):
                raise AssertionError("TensorFlow import attempted")
            return original_import(name, *args, **kwargs)

        with mock.patch("builtins.__import__", side_effect=reject_tensorflow):
            config = get_fine_tuning_configuration(
                "mobilenetv3large_corrected_single_augmentation"
            )
        self.assertEqual(config.optimizer, "Adam")


if __name__ == "__main__":
    unittest.main()
