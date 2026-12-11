"""Metadata and optional construction tests for the DL model factory."""

import importlib.util
import unittest

from ecosort_improvement.deep_learning.models import (
    AUGMENTATION_SPEC,
    EXPECTED_CLASS_COUNT,
    MODEL_CONFIGURATIONS,
    build_model,
    get_model_configuration,
)


TENSORFLOW_AVAILABLE = importlib.util.find_spec("tensorflow") is not None
EXPECTED_ARCHITECTURES = {
    "efficientnetb0",
    "mobilenetv3large",
    "densenet121",
    "resnet50v2",
    "mobilenetv3small",
}


class DeepLearningModelFactoryTests(unittest.TestCase):
    def test_five_architecture_identifiers_and_shared_head_metadata(self) -> None:
        self.assertEqual(set(MODEL_CONFIGURATIONS["comparison"]), EXPECTED_ARCHITECTURES)
        for architecture in EXPECTED_ARCHITECTURES:
            with self.subTest(architecture=architecture):
                config = get_model_configuration(architecture)
                self.assertEqual(config.input_shape, (224, 224, 3))
                self.assertEqual(config.num_classes, EXPECTED_CLASS_COUNT)
                self.assertFalse(config.include_top)
                self.assertIsNone(config.factory_weights)
                self.assertEqual(config.pooling, "GlobalAveragePooling2D")
                self.assertEqual(config.dropout_rate, 0.30)
                self.assertEqual(config.dense_units, 9)
                self.assertEqual(config.dense_activation, "softmax")
                self.assertFalse(config.comparison_backbone_trainable)

    def test_comparison_augmentation_parameters_are_explicit(self) -> None:
        self.assertEqual(AUGMENTATION_SPEC[0], ("RandomFlip", {"mode": "horizontal"}))
        self.assertEqual(AUGMENTATION_SPEC[1], ("RandomRotation", {"factor": 0.08}))
        self.assertEqual(
            AUGMENTATION_SPEC[2],
            (
                "RandomZoom",
                {"height_factor": (-0.10, 0.10), "width_factor": (-0.10, 0.10)},
            ),
        )
        self.assertEqual(AUGMENTATION_SPEC[3], ("RandomContrast", {"factor": 0.10}))

    def test_fine_tuning_modes_are_distinct_and_source_verified(self) -> None:
        self.assertEqual(
            set(MODEL_CONFIGURATIONS["fine_tuning"]),
            {"efficientnetb0", "mobilenetv3large"},
        )
        efficientnet = get_model_configuration("EfficientNetB0", "fine_tuning")
        mobilenet = get_model_configuration("MobileNetV3Large", "fine_tuning")
        self.assertEqual(efficientnet.fine_tuning_boundary, "block7a_expand_conv")
        self.assertIsNone(efficientnet.expected_boundary_index)
        self.assertEqual(mobilenet.fine_tuning_boundary, "expanded_conv_14_expand")
        self.assertEqual(mobilenet.expected_boundary_index, 169)
        self.assertTrue(efficientnet.freeze_batch_normalization)
        self.assertTrue(mobilenet.freeze_batch_normalization)

    def test_efficientnet_preprocessing_remains_explicitly_unresolved(self) -> None:
        config = get_model_configuration("EfficientNetB0")
        self.assertIsNone(config.include_preprocessing)
        with self.assertRaisesRegex(ValueError, "include_preprocessing is unresolved"):
            build_model("EfficientNetB0")

    def test_unknown_architecture_and_mode_are_rejected(self) -> None:
        with self.assertRaisesRegex(ValueError, "Unsupported architecture"):
            get_model_configuration("VGG19")
        with self.assertRaisesRegex(ValueError, "Unknown model mode"):
            get_model_configuration("EfficientNetB0", "inference")

    def test_non_nine_class_counts_are_rejected(self) -> None:
        for count in (0, 8, 10):
            with self.subTest(count=count):
                with self.assertRaisesRegex(ValueError, "exactly 9 classes"):
                    build_model("MobileNetV3Small", num_classes=count)

    def test_finetuning_is_rejected_for_unverified_architectures(self) -> None:
        with self.assertRaisesRegex(ValueError, "Unsupported architecture"):
            get_model_configuration("DenseNet121", "fine_tuning")

    @unittest.skipUnless(TENSORFLOW_AVAILABLE, "TensorFlow is not installed")
    def test_tensorflow_builds_architecture_without_pretrained_weights(self) -> None:
        for architecture in EXPECTED_ARCHITECTURES:
            kwargs = {}
            if architecture == "efficientnetb0":
                kwargs["efficientnet_include_preprocessing"] = True
            with self.subTest(architecture=architecture):
                model = build_model(architecture, **kwargs)
                self.assertEqual(model.input_shape, (None, 224, 224, 3))
                self.assertEqual(model.output_shape, (None, 9))
                self.assertFalse(model.compiled)


if __name__ == "__main__":
    unittest.main()
