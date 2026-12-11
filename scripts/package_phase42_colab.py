"""Create a minimal, checksummed Phase 4.2 Colab code bundle."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
INCLUDED = (
    "src/__init__.py",
    "src/data_catalog.py",
    "src/features/__init__.py",
    "src/features/color.py",
    "src/features/extractor.py",
    "src/features/hog.py",
    "src/features/preprocessing.py",
    "src/features/texture.py",
    "src/experiments/__init__.py",
    "src/experiments/phase42_config.py",
    "src/experiments/phase42_environment.py",
    "src/experiments/phase42_feature_adapter.py",
    "src/experiments/phase42_checkpoint.py",
    "src/experiments/train_only_package.py",
    "src/experiments/phase42_runner.py",
    "requirements-phase42-colab.lock",
    "colab/phase4_2/python-version.txt",
)


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def make_bundle(output: Path) -> tuple[Path, Path]:
    output = Path(output).resolve()
    checksum = output.with_suffix(output.suffix + ".sha256")
    if output.exists() or checksum.exists():
        raise FileExistsError("Refusing to overwrite an existing Colab source bundle.")
    missing = [name for name in INCLUDED if not (ROOT / name).is_file()]
    if missing:
        raise FileNotFoundError(f"Source bundle files are missing: {missing}")
    manifest = {"schema_version": "ecosort-phase42-source-v1",
                "files": {name: sha256(ROOT / name) for name in INCLUDED}}
    output.parent.mkdir(parents=True, exist_ok=True)
    partial = output.with_name(output.name + ".partial")
    if partial.exists():
        raise FileExistsError(f"Temporary bundle path already exists: {partial}")
    try:
        with zipfile.ZipFile(partial, mode="x", compression=zipfile.ZIP_DEFLATED, compresslevel=6) as archive:
            for name in INCLUDED:
                archive.write(ROOT / name, arcname=name)
            archive.writestr("bundle_manifest.json",
                             json.dumps(manifest, sort_keys=True, indent=2) + "\n")
        os.replace(partial, output)
        checksum.write_text(f"{sha256(output)}  {output.name}\n", encoding="ascii")
    except Exception:
        partial.unlink(missing_ok=True)
        raise
    return output, checksum


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path,
                        default=ROOT / "colab" / "phase4_2" / "phase42_colab_source.zip")
    args = parser.parse_args()
    bundle, checksum = make_bundle(args.output)
    print(f"Colab source bundle: {bundle}")
    print(f"SHA-256 sidecar: {checksum}")


if __name__ == "__main__":
    main()
