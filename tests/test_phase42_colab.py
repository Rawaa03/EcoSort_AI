"""Synthetic safeguards for Phase 4.2 Colab packaging and recovery."""

from __future__ import annotations

import hashlib
import json
import tempfile
import unittest
import zipfile
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

from src.experiments import phase42_checkpoint, phase42_environment, phase42_runner
from src.experiments import train_only_package as package
from src.experiments.phase42_config import Candidate
from scripts import package_phase42_colab


class FakeArchive:
    def __init__(self, arrays):
        self.arrays = arrays
        self.requested = []

    def __enter__(self):
        return self

    def __exit__(self, *args):
        return False

    def __getitem__(self, name):
        self.requested.append(name)
        return self.arrays[name]


def synthetic_train_indices() -> np.ndarray:
    selected = []
    start = 0
    for label, total_count in zip(package.CLASS_NAMES, package.CLASS_COUNTS, strict=True):
        selected.extend(range(start, start + package.APPROVED_TRAIN_CLASS_COUNTS[label]))
        start += total_count
    return np.asarray(selected, dtype=np.int64)


def write_synthetic_package(root: Path, *, extra_member: bool = False,
                            corrupt_image_hash: bool = False) -> tuple[Path, Path, np.ndarray]:
    indices = synthetic_train_indices()
    payload = b"synthetic-training-image"
    records = []
    names = []
    for index in indices:
        label, _ = package._class_and_local_index(int(index))
        relative = package.reconstructed_relative_path(int(index))
        archive_name = f"images/{relative}"
        names.append(archive_name)
        digest = hashlib.sha256(payload).hexdigest()
        records.append({"original_index": int(index), "label": label,
                        "source_relative_path": relative, "archive_path": archive_name,
                        "sha256": ("0" * 64 if corrupt_image_hash else digest),
                        "pinned_source_sha256": ("0" * 64 if corrupt_image_hash else digest)})
    manifest = {
        "schema_version": package.SCHEMA_VERSION,
        "provenance_status": "reconstructed_not_historically_verified",
        "provenance_note": package.PROVENANCE_NOTE,
        "source": {"revision": package.SOURCE_REVISION, "remote": package.SOURCE_REMOTE},
        "source_order": "CLASS_NAMES order, then one-based numeric filename suffix",
        "total_source_rows": package.TOTAL_ROWS,
        "training_rows": package.TRAIN_ROWS,
        "train_idx_sha256": package._index_sha256(indices),
        "class_names": list(package.CLASS_NAMES),
        "source_class_counts": dict(zip(package.CLASS_NAMES, package.CLASS_COUNTS, strict=True)),
        "training_class_counts": package._train_class_counts(indices),
        "records": records,
    }
    archive_path = root / "synthetic_train.zip"
    with zipfile.ZipFile(archive_path, "w", compression=zipfile.ZIP_STORED) as archive:
        for name in names:
            archive.writestr(name, payload)
        archive.writestr("manifest.json", json.dumps(manifest))
        if extra_member:
            archive.writestr("test_payload.txt", "must be rejected")
    digest = hashlib.sha256(archive_path.read_bytes()).hexdigest()
    checksum_path = root / "synthetic_train.zip.sha256"
    checksum_path.write_text(f"{digest}  {archive_path.name}\n", encoding="ascii")
    return archive_path, checksum_path, indices


class TrainOnlyPackageTests(unittest.TestCase):
    def test_train_index_reader_requests_only_train_idx(self):
        indices = synthetic_train_indices()
        fake = FakeArchive({"train_idx": indices, "test_idx": np.arange(951)})
        with patch.object(package.np, "load", return_value=fake), \
             patch.object(package, "APPROVED_TRAIN_IDX_SHA256", package._index_sha256(indices)):
            actual = package.load_train_indices(Path("unused.npz"))
        self.assertEqual(actual.tolist(), indices.tolist())
        self.assertEqual(fake.requested, ["train_idx"])

    def test_reconstructed_mapping_is_deterministic(self):
        self.assertEqual(package.reconstructed_relative_path(0), "Cardboard_1.jpg")
        self.assertEqual(package.reconstructed_relative_path(461), "Food Organics_1.jpg")
        self.assertEqual(package.reconstructed_relative_path(4751), "Vegetation_436.jpg")
        self.assertEqual(package._class_and_local_index(2082), ("Miscellaneous Trash", 0))

    def test_package_hash_manifest_order_and_all_training_file_hashes(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            archive, checksum, indices = write_synthetic_package(root)
            destination = root / "extracted"
            with patch.object(package, "APPROVED_TRAIN_IDX_SHA256", package._index_sha256(indices)):
                result = package.extract_and_validate_train_only_package(archive, checksum, destination)
            self.assertEqual(len(result.records), package.TRAIN_ROWS)
            self.assertEqual(result.train_indices.tolist(), indices.tolist())
            self.assertEqual(result.records[0].relative_path, "Cardboard_1.jpg")
            self.assertTrue(all(record.path.is_file() and record.sha256 for record in result.records))
            self.assertEqual(len(list(destination.rglob("*.jpg"))), package.TRAIN_ROWS)

    def test_package_rejects_unlisted_test_member(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            archive, checksum, indices = write_synthetic_package(root, extra_member=True)
            with patch.object(package, "APPROVED_TRAIN_IDX_SHA256", package._index_sha256(indices)):
                with self.assertRaisesRegex(ValueError, "outside the approved training-only manifest"):
                    package.extract_and_validate_train_only_package(archive, checksum, root / "out")

    def test_package_rejects_training_image_hash_mismatch(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            archive, checksum, indices = write_synthetic_package(root, corrupt_image_hash=True)
            with patch.object(package, "APPROVED_TRAIN_IDX_SHA256", package._index_sha256(indices)):
                with self.assertRaisesRegex(ValueError, "Training image hash mismatch"):
                    package.extract_and_validate_train_only_package(archive, checksum, root / "out")

    def test_reconstructed_path_builder_does_not_enumerate_source_tree(self):
        source = Path(package.__file__).read_text(encoding="utf-8")
        self.assertNotIn("source_root.rglob(", source)
        self.assertNotIn("discover_labeled_images", source)
        self.assertNotIn('archive["test_idx"]', source)
        self.assertNotIn("feature_matrices.npz", source)


class PortableRuntimeTests(unittest.TestCase):
    def test_linux_disk_guard_uses_runtime_path_and_fails_below_five_gib(self):
        with tempfile.TemporaryDirectory() as directory:
            calls = []
            def usage(path):
                calls.append(Path(path))
                return SimpleNamespace(free=6 * 1024**3)
            result = phase42_runner.check_disk_space("posix", Path(directory) / "runtime", usage)
            self.assertEqual(result["runtime_free_gb"], 6.0)
            self.assertEqual(calls, [Path(directory) / "runtime"])
            with self.assertRaisesRegex(RuntimeError, "minimum is 5 GiB"):
                phase42_runner.check_disk_space(
                    "posix", Path(directory) / "low", lambda _: SimpleNamespace(free=4 * 1024**3))

    def test_runtime_lock_rejects_mismatch_without_installing(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            lock = root / "requirements.lock"
            python_lock = root / "python.txt"
            lock.write_text("numpy==1.0\n", encoding="utf-8")
            python_lock.write_text("3.15.0\n", encoding="utf-8")
            with patch.object(phase42_environment.platform, "python_version", return_value="3.15.0"), \
                 patch.object(phase42_environment.importlib.metadata, "version", return_value="1.0"):
                self.assertEqual(phase42_environment.validate_runtime(lock, python_lock)["packages"]["numpy"], "1.0")
            with patch.object(phase42_environment.platform, "python_version", return_value="3.12.0"):
                with self.assertRaisesRegex(RuntimeError, "runtime mismatch"):
                    phase42_environment.validate_runtime(lock, python_lock)

    def test_current_project_runtime_matches_the_exact_lock(self):
        root = Path(__file__).resolve().parents[1]
        validated = phase42_environment.validate_runtime(
            root / "requirements-phase42-colab.lock",
            root / "colab/phase4_2/python-version.txt",
        )
        self.assertEqual(validated["python"], "3.15.0")

    def test_runner_has_no_historical_split_matrix_or_phase5_input_path(self):
        source = Path(phase42_runner.__file__).read_text(encoding="utf-8")
        self.assertNotIn("SPLIT_PATH", source)
        self.assertNotIn("FEATURES_PATH", source)
        self.assertNotIn("test_idx", source)
        self.assertNotIn("results/phase5", source)
        self.assertIn("extract_and_validate_train_only_package", source)


class CheckpointTests(unittest.TestCase):
    def test_checkpoint_resume_restores_only_checksummed_events(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory)
            store = phase42_checkpoint.CheckpointStore(path, {"package": "abc", "seed": 42}, resume=False)
            store.commit("fold:1", {"macro_f1": 0.5})
            resumed = phase42_checkpoint.CheckpointStore(path, {"package": "abc", "seed": 42}, resume=True)
            self.assertEqual(resumed.state["completed"]["fold:1"]["macro_f1"], 0.5)
            with self.assertRaisesRegex(ValueError, "signature differs"):
                phase42_checkpoint.CheckpointStore(path, {"package": "changed", "seed": 42}, resume=True)

    def test_corrupt_latest_checkpoint_falls_back_to_last_committed_snapshot(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory)
            store = phase42_checkpoint.CheckpointStore(path, {"seed": 42}, resume=False)
            store.commit("one", {"value": 1})
            store.commit("two", {"value": 2})
            latest = path / "checkpoint-0002.json"
            latest.write_text("corrupt", encoding="utf-8")
            resumed = phase42_checkpoint.CheckpointStore(path, {"seed": 42}, resume=True)
            self.assertIn("one", resumed.state["completed"])
            self.assertNotIn("two", resumed.state["completed"])

    def test_completed_inner_folds_are_reused_without_another_fit(self):
        candidate = Candidate("synthetic", "42-A", "KNN", "color", tuple())
        completed = {index: {"macro_f1": 0.4 + index / 10,
                             "fit_seconds": 1.0, "prediction_seconds": 0.1}
                     for index in range(3)}
        with patch.object(phase42_runner, "build_pipeline", side_effect=AssertionError("fit must not rerun")):
            values = phase42_runner._evaluate_inner(
                candidate, np.zeros((6, 2)), np.array(["A"] * 6),
                np.arange(6), [(np.array([0, 1, 2]), np.array([3, 4, 5]))] * 3,
                completed,
            )
        self.assertEqual(values["macro_f1"], [0.4, 0.5, 0.6000000000000001])


class NotebookGuardTests(unittest.TestCase):
    def test_notebook_starts_gated_and_has_no_auto_install_or_output(self):
        notebook_path = Path(__file__).resolve().parents[1] / "colab/phase4_2/EcoSort_Phase4_2_Colab.ipynb"
        notebook = json.loads(notebook_path.read_text(encoding="utf-8"))
        text = "\n".join("".join(cell.get("source", [])) for cell in notebook["cells"])
        self.assertIn("ALLOW_MANUAL_DRIVE_MOUNT = False", text)
        self.assertIn("RUN_PHASE42 = False", text)
        self.assertIn('PHASE42_APPROVAL == \"I_APPROVE_PHASE42\"', text)
        self.assertNotIn("pip install", text.lower())
        self.assertTrue(all(cell.get("outputs", []) == [] for cell in notebook["cells"] if cell["cell_type"] == "code"))
        self.assertTrue(all(cell.get("execution_count") is None for cell in notebook["cells"] if cell["cell_type"] == "code"))


class SourceBundleTests(unittest.TestCase):
    def test_bundle_whitelist_excludes_dataset_and_phase5_artifacts(self):
        self.assertFalse(any("phase5" in item.lower() for item in package_phase42_colab.INCLUDED))
        self.assertFalse(any(item.startswith("data/") or item.startswith("results/") for item in package_phase42_colab.INCLUDED))
        with tempfile.TemporaryDirectory() as directory:
            bundle, sidecar = package_phase42_colab.make_bundle(Path(directory) / "source.zip")
            self.assertTrue(bundle.is_file())
            self.assertTrue(sidecar.is_file())
            with zipfile.ZipFile(bundle) as archive:
                names = archive.namelist()
            self.assertIn("bundle_manifest.json", names)
            self.assertFalse(any("phase5" in name.lower() or "feature_matrices" in name for name in names))


if __name__ == "__main__":
    unittest.main()
