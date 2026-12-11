"""Build and validate a reconstructed, strictly train-only RealWaste package.

This mapping is reconstructed from the pinned source and the Phase 3 train_idx.
It is not proof of the exact image-to-row mapping used by Phase 2.
"""

from __future__ import annotations

import hashlib
import json
import os
import shutil
import subprocess
import zipfile
from dataclasses import dataclass
from pathlib import Path, PurePosixPath
from typing import Any

import numpy as np

SOURCE_REVISION = "c626504f80c98ffe0d437e8ebf65a642e8d9fdba"
SOURCE_REMOTE = "https://huggingface.co/datasets/shahzaibvohra/realwaste"
SOURCE_IMAGE_ROOT = Path(__file__).resolve().parents[2] / "data" / "raw" / "realwaste-hf"
SPLIT_PATH = Path(__file__).resolve().parents[2] / "results" / "phase3" / "split_indices.npz"
TOTAL_ROWS = 4752
TRAIN_ROWS = 3801
CLASS_NAMES = (
    "Cardboard", "Food Organics", "Glass", "Metal", "Miscellaneous Trash",
    "Paper", "Plastic", "Textile Trash", "Vegetation",
)
CLASS_COUNTS = (461, 411, 420, 790, 495, 500, 921, 318, 436)
SCHEMA_VERSION = "ecosort-phase42-train-only-v1"
APPROVED_TRAIN_IDX_SHA256 = "4870b2900e28137872c0ea1a6ea57d7022bd739a9a7f82ad3a3d4b207b85e5eb"
APPROVED_TRAIN_CLASS_COUNTS = {
    "Cardboard": 369, "Food Organics": 329, "Glass": 336, "Metal": 632,
    "Miscellaneous Trash": 396, "Paper": 400, "Plastic": 736,
    "Textile Trash": 254, "Vegetation": 349,
}
PROVENANCE_NOTE = (
    "Reconstructed from the pinned Hugging Face source using Phase 3 train_idx, "
    "the documented class order, published class counts, and one-based numeric "
    "image filenames. Exact historical Phase 2 image-to-row identity is not verified."
)


@dataclass(frozen=True)
class TrainingRecord:
    original_index: int
    label: str
    relative_path: str
    path: Path
    sha256: str | None = None


@dataclass(frozen=True)
class TrainingPackage:
    records: tuple[TrainingRecord, ...]
    train_indices: np.ndarray
    package_sha256: str
    manifest: dict[str, Any]


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _index_sha256(indices: np.ndarray | list[int]) -> str:
    canonical = np.asarray(indices, dtype="<i8")
    return hashlib.sha256(canonical.tobytes(order="C")).hexdigest()


def load_train_indices(split_path: Path = SPLIT_PATH) -> np.ndarray:
    """Read only train_idx. Never enumerate or request any other NPZ member."""
    with np.load(Path(split_path), allow_pickle=False) as archive:
        indices = np.asarray(archive["train_idx"], dtype=np.int64).copy()
    if indices.ndim != 1 or indices.size != TRAIN_ROWS:
        raise ValueError(f"Expected exactly {TRAIN_ROWS} one-dimensional training indices.")
    if np.unique(indices).size != TRAIN_ROWS:
        raise ValueError("train_idx contains duplicate rows.")
    if int(indices.min()) < 0 or int(indices.max()) >= TOTAL_ROWS:
        raise ValueError("train_idx contains an out-of-range original row index.")
    if _index_sha256(indices) != APPROVED_TRAIN_IDX_SHA256:
        raise ValueError("train_idx differs from the approved Phase 3 training-index sequence.")
    if _train_class_counts(indices) != APPROVED_TRAIN_CLASS_COUNTS:
        raise ValueError("train_idx does not yield the approved reconstructed class counts.")
    return indices


def _class_and_local_index(original_index: int) -> tuple[str, int]:
    if original_index < 0 or original_index >= TOTAL_ROWS:
        raise ValueError(f"Original row index is outside [0, {TOTAL_ROWS - 1}].")
    start = 0
    for label, count in zip(CLASS_NAMES, CLASS_COUNTS, strict=True):
        if original_index < start + count:
            return label, original_index - start
        start += count
    raise AssertionError("Class ranges did not cover the expected dataset rows.")


def reconstructed_relative_path(original_index: int) -> str:
    """Map one index to a source path without enumerating any non-training file."""
    label, local_index = _class_and_local_index(int(original_index))
    # The pinned RealWaste mirror uses flat, one-based names such as Class_1.jpg.
    return f"{label}_{local_index + 1}.jpg"


def verify_pinned_source(source_root: Path = SOURCE_IMAGE_ROOT) -> dict[str, str]:
    """Verify repository identity from Git metadata without listing image paths."""
    source_root = Path(source_root).resolve()

    def git(*args: str) -> str:
        try:
            return subprocess.check_output(
                ["git", "-C", str(source_root), *args],
                text=True, stderr=subprocess.PIPE,
            ).strip()
        except (OSError, subprocess.CalledProcessError) as exc:
            raise RuntimeError(f"Cannot verify pinned Hugging Face source: {exc}") from exc

    revision = git("rev-parse", "HEAD")
    remote = git("remote", "get-url", "origin").rstrip("/")
    if revision != SOURCE_REVISION:
        raise RuntimeError(f"Wrong RealWaste source revision: {revision}; expected {SOURCE_REVISION}.")
    if remote.removesuffix(".git") != SOURCE_REMOTE:
        raise RuntimeError(f"Wrong RealWaste source remote: {remote}.")
    return {"revision": revision, "remote": remote}


def verify_training_files_against_git(
    records: tuple[TrainingRecord, ...], source_root: Path = SOURCE_IMAGE_ROOT,
) -> dict[str, str]:
    """Verify only selected train paths against the pinned Git working tree."""
    source_root = Path(source_root).resolve()
    hashes = {}
    paths = [record.relative_path for record in records]
    # Chunk pathspecs to stay below Windows command-length limits. These Git
    # operations resolve only the selected training paths; they never enumerate
    # or inspect held-out paths.
    for start in range(0, len(paths), 150):
        chunk = paths[start:start + 150]
        try:
            subprocess.run(["git", "-C", str(source_root), "ls-files", "--error-unmatch", "--", *chunk],
                           stdout=subprocess.DEVNULL, stderr=subprocess.PIPE, check=True)
            subprocess.run(["git", "-C", str(source_root), "diff", "--quiet", "HEAD", "--", *chunk],
                           stdout=subprocess.DEVNULL, stderr=subprocess.PIPE, check=True)
        except (OSError, subprocess.CalledProcessError) as exc:
            raise RuntimeError(f"Training files do not match the pinned Git revision: {exc}") from exc
    hashes: dict[str, str] = {}
    for record in records:
        hashes[record.relative_path] = _sha256_file(record.path)
    return hashes


def reconstructed_training_records(
    train_indices: np.ndarray, source_root: Path = SOURCE_IMAGE_ROOT,
) -> tuple[TrainingRecord, ...]:
    """Resolve only paths produced from train_idx; never scan the image tree."""
    indices = np.asarray(train_indices, dtype=np.int64)
    if indices.ndim != 1 or indices.size != TRAIN_ROWS or np.unique(indices).size != TRAIN_ROWS:
        raise ValueError("Expected 3,801 unique training indices.")
    records: list[TrainingRecord] = []
    root = Path(source_root).resolve()
    for raw_index in indices:
        index = int(raw_index)
        label, _ = _class_and_local_index(index)
        relative = reconstructed_relative_path(index)
        path = root / relative
        if not path.is_file():
            raise FileNotFoundError(
                f"Expected reconstructed training image is missing for index {index}: {relative}"
            )
        records.append(TrainingRecord(index, label, relative, path))
    if len({record.relative_path for record in records}) != TRAIN_ROWS:
        raise ValueError("Reconstructed training paths are not unique.")
    return tuple(records)


def _train_class_counts(indices: np.ndarray) -> dict[str, int]:
    result = {name: 0 for name in CLASS_NAMES}
    for index in indices:
        label, _ = _class_and_local_index(int(index))
        result[label] += 1
    return result


def _zip_info(name: str) -> zipfile.ZipInfo:
    info = zipfile.ZipInfo(name, date_time=(1980, 1, 1, 0, 0, 0))
    info.compress_type = zipfile.ZIP_STORED
    info.external_attr = 0o100644 << 16
    return info


def build_train_only_package(
    output_path: Path,
    source_root: Path = SOURCE_IMAGE_ROOT,
    split_path: Path = SPLIT_PATH,
) -> tuple[Path, Path, dict[str, Any]]:
    """Create a deterministic ZIP containing only the 3,801 mapped train images."""
    output_path = Path(output_path).resolve()
    checksum_path = output_path.with_suffix(output_path.suffix + ".sha256")
    if output_path.exists() or checksum_path.exists():
        raise FileExistsError("Refusing to overwrite an existing training package or checksum.")
    source_info = verify_pinned_source(source_root)
    indices = load_train_indices(split_path)
    records = reconstructed_training_records(indices, source_root)
    pinned_file_hashes = verify_training_files_against_git(records, source_root)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    temp_path = output_path.with_name(output_path.name + ".partial")
    if temp_path.exists():
        raise FileExistsError(f"Temporary package path already exists: {temp_path}")

    rows: list[dict[str, Any]] = []
    try:
        with zipfile.ZipFile(temp_path, mode="x", allowZip64=True) as archive:
            for record in records:
                archive_path = f"images/{record.relative_path}"
                file_digest = hashlib.sha256()
                with record.path.open("rb") as source, archive.open(_zip_info(archive_path), "w") as target:
                    for block in iter(lambda: source.read(1024 * 1024), b""):
                        file_digest.update(block)
                        target.write(block)
                if file_digest.hexdigest() != pinned_file_hashes[record.relative_path]:
                    raise RuntimeError(f"Training file changed while packaging: {record.relative_path}")
                rows.append({
                    "original_index": record.original_index,
                    "label": record.label,
                    "source_relative_path": record.relative_path,
                    "archive_path": archive_path,
                    "sha256": file_digest.hexdigest(),
                    "pinned_source_sha256": pinned_file_hashes[record.relative_path],
                })
            manifest = {
                "schema_version": SCHEMA_VERSION,
                "provenance_status": "reconstructed_not_historically_verified",
                "provenance_note": PROVENANCE_NOTE,
                "source": source_info,
                "source_order": "CLASS_NAMES order, then one-based numeric filename suffix",
                "total_source_rows": TOTAL_ROWS,
                "training_rows": TRAIN_ROWS,
                "train_idx_sha256": _index_sha256(indices),
                "class_names": list(CLASS_NAMES),
                "source_class_counts": dict(zip(CLASS_NAMES, CLASS_COUNTS, strict=True)),
                "training_class_counts": _train_class_counts(indices),
                "records": rows,
            }
            manifest_bytes = (json.dumps(manifest, ensure_ascii=False, sort_keys=True, indent=2) + "\n").encode("utf-8")
            archive.writestr(_zip_info("manifest.json"), manifest_bytes)
        os.replace(temp_path, output_path)
        package_hash = _sha256_file(output_path)
        checksum_path.write_text(f"{package_hash}  {output_path.name}\n", encoding="ascii")
        return output_path, checksum_path, manifest
    except Exception:
        temp_path.unlink(missing_ok=True)
        raise


def _safe_archive_path(value: str) -> str:
    path = PurePosixPath(value)
    if path.is_absolute() or not path.parts or any(part in {"..", "."} for part in path.parts):
        raise ValueError(f"Unsafe package path: {value}")
    return path.as_posix()


def extract_and_validate_train_only_package(
    package_path: Path,
    checksum_path: Path,
    destination: Path,
) -> TrainingPackage:
    """Validate package identity and hashes, then extract only manifest train rows."""
    package_path = Path(package_path).resolve()
    checksum_path = Path(checksum_path).resolve()
    destination = Path(destination).resolve()
    checksum_parts = checksum_path.read_text(encoding="ascii").strip().split()
    if (len(checksum_parts) != 2 or checksum_parts[0] != _sha256_file(package_path) or
            checksum_parts[1] != package_path.name):
        raise ValueError("Training package SHA-256 validation failed.")

    with zipfile.ZipFile(package_path, "r") as archive:
        infos = archive.infolist()
        names = [info.filename for info in infos]
        if len(names) != len(set(names)) or "manifest.json" not in names:
            raise ValueError("Training package has duplicate entries or lacks manifest.json.")
        manifest = json.loads(archive.read("manifest.json").decode("utf-8"))
        if manifest.get("schema_version") != SCHEMA_VERSION:
            raise ValueError("Unsupported training package schema.")
        if manifest.get("source", {}).get("revision") != SOURCE_REVISION:
            raise ValueError("Training package source revision does not match the approved pin.")
        if manifest.get("source", {}).get("remote", "").rstrip("/").removesuffix(".git") != SOURCE_REMOTE:
            raise ValueError("Training package source remote does not match the approved repository.")
        if (manifest.get("total_source_rows") != TOTAL_ROWS or
                manifest.get("training_rows") != TRAIN_ROWS or
                manifest.get("class_names") != list(CLASS_NAMES) or
                manifest.get("source_class_counts") != dict(zip(CLASS_NAMES, CLASS_COUNTS, strict=True))):
            raise ValueError("Training package source dimensions or class ordering are invalid.")
        if manifest.get("provenance_status") != "reconstructed_not_historically_verified":
            raise ValueError("Package provenance status is missing or misleading.")
        rows = manifest.get("records")
        if not isinstance(rows, list) or len(rows) != TRAIN_ROWS:
            raise ValueError(f"Package must contain exactly {TRAIN_ROWS} training records.")
        indices = np.asarray([int(row["original_index"]) for row in rows], dtype=np.int64)
        if np.unique(indices).size != TRAIN_ROWS or int(indices.min()) < 0 or int(indices.max()) >= TOTAL_ROWS:
            raise ValueError("Package training indices are duplicated or out of range.")
        if manifest.get("train_idx_sha256") != _index_sha256(indices):
            raise ValueError("Package train_idx digest does not match its ordered records.")
        if manifest.get("train_idx_sha256") != APPROVED_TRAIN_IDX_SHA256:
            raise ValueError("Package indices do not match the approved Phase 3 train_idx sequence.")
        expected_counts = _train_class_counts(indices)
        if expected_counts != APPROVED_TRAIN_CLASS_COUNTS:
            raise ValueError("Package class counts differ from the approved reconstructed training split.")
        if manifest.get("training_class_counts") != expected_counts:
            raise ValueError("Package per-class training counts do not match its indices.")

        expected_names = {"manifest.json"}
        seen_paths: set[str] = set()
        validated_rows: list[dict[str, Any]] = []
        for row in rows:
            index = int(row["original_index"])
            label, _ = _class_and_local_index(index)
            relative = reconstructed_relative_path(index)
            archive_path = _safe_archive_path(str(row["archive_path"]))
            if row.get("label") != label or row.get("source_relative_path") != relative:
                raise ValueError("Package row label/path violates the reconstructed index mapping.")
            if archive_path != f"images/{relative}" or archive_path in seen_paths:
                raise ValueError("Package contains an unexpected or duplicate image path.")
            if not isinstance(row.get("sha256"), str) or len(row["sha256"]) != 64:
                raise ValueError("Package row lacks a valid image SHA-256.")
            if row.get("pinned_source_sha256") != row["sha256"]:
                raise ValueError("Package file hash does not match its pinned-source hash.")
            if archive_path not in names:
                raise ValueError(f"Training image is missing from package: {archive_path}")
            seen_paths.add(archive_path)
            expected_names.add(archive_path)
            validated_rows.append(row)
        if set(names) != expected_names:
            raise ValueError("Package contains files outside the approved training-only manifest.")
        for info in infos:
            mode = (info.external_attr >> 16) & 0o170000
            if mode == 0o120000:
                raise ValueError("Symbolic links are not allowed in the training package.")

        marker_path = destination / ".ecosort-package.json"
        if destination.exists():
            if not marker_path.is_file():
                raise FileExistsError("Existing extraction directory is not a validated package resume target.")
            marker = json.loads(marker_path.read_text(encoding="utf-8"))
            if marker.get("package_sha256") != checksum_parts[0]:
                raise ValueError("Existing extracted files belong to a different training package.")
            expected_files = {row["archive_path"] for row in validated_rows}
            existing_files = {
                path.relative_to(destination).as_posix()
                for path in destination.rglob("*") if path.is_file() and path != marker_path
            }
            if existing_files != expected_files:
                raise ValueError("Existing extraction directory has unexpected or missing files.")
            extracted = []
            for row in validated_rows:
                relative = _safe_archive_path(row["archive_path"])
                target = destination.joinpath(*PurePosixPath(relative).parts).resolve()
                if _sha256_file(target) != row["sha256"]:
                    raise ValueError(f"Existing training image hash mismatch: {relative}")
                extracted.append(TrainingRecord(
                    int(row["original_index"]), row["label"], row["source_relative_path"],
                    target, row["sha256"],
                ))
            return TrainingPackage(tuple(extracted), indices, checksum_parts[0], manifest)

        destination.mkdir(parents=True, exist_ok=False)
        extracted: list[TrainingRecord] = []
        try:
            for row in validated_rows:
                relative = _safe_archive_path(row["archive_path"])
                target = destination.joinpath(*PurePosixPath(relative).parts).resolve()
                if not target.is_relative_to(destination):
                    raise ValueError("Training package path escapes extraction directory.")
                target.parent.mkdir(parents=True, exist_ok=True)
                digest = hashlib.sha256()
                with archive.open(relative, "r") as source, target.open("xb") as output:
                    for block in iter(lambda: source.read(1024 * 1024), b""):
                        digest.update(block)
                        output.write(block)
                if digest.hexdigest() != row["sha256"]:
                    raise ValueError(f"Training image hash mismatch: {relative}")
                extracted.append(TrainingRecord(
                    int(row["original_index"]), row["label"], row["source_relative_path"],
                    target, row["sha256"],
                ))
            with marker_path.open("x", encoding="utf-8", newline="\n") as marker_stream:
                json.dump({"package_sha256": checksum_parts[0],
                           "train_idx_sha256": manifest["train_idx_sha256"]}, marker_stream,
                          sort_keys=True)
        except Exception:
            shutil.rmtree(destination, ignore_errors=True)
            raise

    return TrainingPackage(tuple(extracted), indices, checksum_parts[0], manifest)
