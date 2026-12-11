"""Build the explicitly reconstructed Phase 4.2 train-only image package."""

from __future__ import annotations

import argparse
from pathlib import Path

from src.experiments.train_only_package import (
    SOURCE_IMAGE_ROOT, SPLIT_PATH, build_train_only_package,
)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--confirm-training-only-package", action="store_true",
                        help="Confirm reading and packaging only the 3,801 train_idx images.")
    parser.add_argument("--source-root", type=Path, default=SOURCE_IMAGE_ROOT)
    parser.add_argument("--split", type=Path, default=SPLIT_PATH)
    parser.add_argument("--output", type=Path,
                        default=Path("results/phase4_2_colab/input/phase42_train_only.zip"))
    args = parser.parse_args()
    if not args.confirm_training_only_package:
        parser.error("No package was created. Re-run with --confirm-training-only-package after review.")
    package, checksum, manifest = build_train_only_package(args.output, args.source_root, args.split)
    print(f"Training-only package: {package}")
    print(f"SHA-256 sidecar: {checksum}")
    print(f"Rows: {manifest['training_rows']}; provenance: {manifest['provenance_status']}")
    print(f"Source revision: {manifest['source']['revision']}")


if __name__ == "__main__":
    main()
