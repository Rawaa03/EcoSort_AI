"""Run a small real-image extraction check without training a classifier."""

from __future__ import annotations

import argparse
import time
from collections import defaultdict

import numpy as np

from src.data_catalog import CLASS_NAMES, DEFAULT_IMAGE_ROOT, discover_labeled_images
from src.features import FEATURE_SETS, extract_feature_set, preprocess_image


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--images-per-class", type=int, default=1, help="Small deterministic sample size per class (default: 1).")
    args = parser.parse_args()
    if args.images_per_class < 1:
        parser.error("--images-per-class must be at least 1")

    records_by_class = defaultdict(list)
    for record in discover_labeled_images(DEFAULT_IMAGE_ROOT):
        if len(records_by_class[record.label]) < args.images_per_class:
            records_by_class[record.label].append(record)
    records = [record for label in CLASS_NAMES for record in records_by_class[label]]
    if not records:
        raise SystemExit(f"No labeled images found under {DEFAULT_IMAGE_ROOT}")

    dimensions: dict[str, int] = {}
    start = time.perf_counter()
    for record in records:
        prepared = preprocess_image(record.path)
        print(f"\n{record.label}: {record.relative_path}")
        print(f"  RGB shape: {prepared.rgb.shape}; dtypes: {prepared.rgb.dtype}/{prepared.gray.dtype}")
        for feature_set in FEATURE_SETS:
            vector, names = extract_feature_set(prepared, feature_set)  # type: ignore[arg-type]
            dimensions[feature_set] = vector.size
            print(
                f"  {feature_set:8s}: shape={vector.shape}, names={len(names)}, "
                f"finite={bool(np.isfinite(vector).all())}, min={vector.min():.5f}, "
                f"max={vector.max():.5f}, first3={vector[:3].tolist()}"
            )
    elapsed = time.perf_counter() - start
    print(f"\nImages checked: {len(records)}")
    print(f"Feature dimensions: {dimensions}")
    print(f"Elapsed extraction time: {elapsed:.3f} s ({elapsed / len(records):.3f} s/image)")


if __name__ == "__main__":
    main()
