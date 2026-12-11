"""Synthetic checks for study configuration and dependency declarations."""

import json
import re
import unittest
from pathlib import Path

from ecosort_improvement.classical.configurations import EXPERIMENT_CONFIGS
from ecosort_improvement.deep_learning.preprocessing import RESIZE_PROFILES
from ecosort_improvement.deep_learning.training_config import (
    FINE_TUNING_CONFIGURATIONS,
    INVALID_COMPARISON_CONFIGURATIONS,
)
from ecosort_improvement.inference.common import CLASS_NAMES


STUDY_ROOT = Path(__file__).resolve().parents[1]


class ProjectConfigurationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.config = json.loads(
            (STUDY_ROOT / "configs" / "project_config.json").read_text(
                encoding="utf-8"
            )
        )
        cls.requirements = (
            STUDY_ROOT / "requirements-study.txt"
        ).read_text(encoding="utf-8")

    def test_class_order_and_input_dimensions_are_verified(self) -> None:
        self.assertEqual(tuple(self.config["class_order"]["labels"]), CLASS_NAMES)
        self.assertEqual(self.config["class_order"]["source"], "configs/class_names.json")
        self.assertEqual(self.config["input_sizes"]["classical_rgb"], [96, 96, 3])
        self.assertEqual(
            self.config["input_sizes"]["deep_learning_rgb"], [224, 224, 3]
        )

    def test_configuration_identifiers_match_source_registries(self) -> None:
        self.assertEqual(
            self.config["classical"]["experiment_configuration_ids"],
            list(EXPERIMENT_CONFIGS),
        )
        self.assertEqual(
            self.config["classical"]["inference_configuration"],
            {
                "id": "E3",
                "feature_set": "Color + LBP",
                "feature_order": ["Color", "LBP"],
                "feature_dimensions": [60, 10],
                "total_feature_dimension": 70,
            },
        )
        dl_config = self.config["deep_learning"]
        self.assertEqual(
            set(dl_config["preprocessing_profile_ids"]), set(RESIZE_PROFILES)
        )
        self.assertEqual(
            {item["id"] for item in dl_config["fine_tuning_configuration_ids"]},
            set(FINE_TUNING_CONFIGURATIONS) | set(INVALID_COMPARISON_CONFIGURATIONS),
        )

    def test_dependency_groups_cover_actual_external_imports(self) -> None:
        mandatory = self._requirement_section(
            "Mandatory core:", "Required for Color"
        )
        color_required = self._requirement_section(
            "Required for Color", "Optional:"
        )
        optional = self._requirement_section("Optional:", None)
        active = {
            line.strip().lower()
            for line in self.requirements.splitlines()
            if line.strip() and not line.lstrip().startswith("#")
        }
        for package in ("numpy", "Pillow", "scikit-image", "scikit-learn", "joblib"):
            self.assertIn(package, mandatory)
        self.assertIn("opencv-python", color_required)
        self.assertIn("# tensorflow", optional)
        self.assertNotIn("keras", active)
        self.assertNotIn("pytest", active)

    def test_versions_and_machine_specific_paths_are_not_claimed(self) -> None:
        active_requirements = [
            line.strip()
            for line in self.requirements.splitlines()
            if line.strip() and not line.lstrip().startswith("#")
        ]
        self.assertTrue(
            all(not re.search(r"(?:==|~=|>=|<=|>|<)", line) for line in active_requirements)
        )
        self.assertIsNone(self.config["deep_learning"]["compatibility"]["python_version"])
        serialized = json.dumps(self.config).lower()
        for forbidden in ("d:\\", "c:\\", "g:\\", "my drive", "credentials"):
            self.assertNotIn(forbidden, serialized)

    def test_tensorflow_and_checkpoint_limitations_are_explicit(self) -> None:
        compatibility = self.config["deep_learning"]["compatibility"]
        self.assertIsNone(compatibility["efficientnet_include_preprocessing"])
        self.assertIn("Not pinned", compatibility["tensorflow_keras_versions"])
        self.assertIn("Not established", compatibility["checkpoint_compatibility"])

    def _requirement_section(self, start: str, end: str | None) -> str:
        start_index = self.requirements.index(start)
        content = self.requirements[start_index:]
        if end is not None:
            content = content[: content.index(end)]
        return content


if __name__ == "__main__":
    unittest.main()
