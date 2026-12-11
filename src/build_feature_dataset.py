"""Build tabular feature matrices from RealWaste without fitting a model."""

from __future__ import annotations

import argparse
import json
import time
from collections import Counter
from pathlib import Path

import numpy as np

from src.data_catalog import CLASS_NAMES, DEFAULT_IMAGE_ROOT, discover_labeled_images
from src.features.color import color_feature_names
from src.features.extractor import extract_feature_set
from src.features.hog import hog_feature_names
from src.features.preprocessing import IMAGE_SIZE, preprocess_image
from src.features.texture import lbp_feature_names

ROOT = Path(__file__).resolve().parents[1]
OUTPUT_DIR = ROOT / "data" / "processed"
FULL_OUTPUT = OUTPUT_DIR / "feature_matrices.npz"
SAMPLE_OUTPUT = OUTPUT_DIR / "feature_matrices_sample.npz"
MANIFEST_PATH = OUTPUT_DIR / "feature_manifest.json"
EXPECTED_IMAGE_COUNT = 4752
PUBLISHED_COUNTS = {
    "Cardboard": 461,
    "Food Organics": 411,
    "Glass": 420,
    "Metal": 790,
    "Miscellaneous Trash": 495,
    "Paper": 500,
    "Plastic": 921,
    "Textile Trash": 318,
    "Vegetation": 436,
}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    scope = parser.add_mutually_exclusive_group()
    scope.add_argument("--all", action="store_true", help="Process all 4,752 labeled images.")
    scope.add_argument("--limit", type=int, default=9, help="Process only the first N labeled images (default: 9).")
    parser.add_argument("--overwrite", action="store_true", help="Replace existing output files explicitly.")
    args = parser.parse_args()
    if not args.all and args.limit < 1:
        parser.error("--limit must be at least 1")

    records = discover_labeled_images(DEFAULT_IMAGE_ROOT)
    if args.all:
        if len(records) != EXPECTED_IMAGE_COUNT:
            raise SystemExit(f"Expected {EXPECTED_IMAGE_COUNT} labeled images, found {len(records)}.")
        counts = Counter(record.label for record in records)
        if counts != Counter(PUBLISHED_COUNTS):
            raise SystemExit(f"Class counts differ from the inspected RealWaste metadata: {dict(counts)}")
        selected = records
        output_path = FULL_OUTPUT
    else:
        selected = []
        seen_labels = set()
        for record in records:
            if record.label not in seen_labels:
                selected.append(record)
                seen_labels.add(record.label)
                if len(selected) == args.limit:
                    break
        if len(selected) < args.limit:
            for record in records:
                if record not in selected:
                    selected.append(record)
                    if len(selected) == args.limit:
                        break
        output_path = SAMPLE_OUTPUT
        if not selected:
            raise SystemExit(f"No labeled images found in {DEFAULT_IMAGE_ROOT}")

    manifest_path = MANIFEST_PATH if args.all else OUTPUT_DIR / "feature_manifest_sample.json"
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    existing = [path for path in (output_path, manifest_path) if path.exists()]
    if existing and not args.overwrite:
        raise SystemExit(f"Output already exists; pass --overwrite to replace it: {existing}")

    feature_names = {
        "color": color_feature_names(),
        "lbp": lbp_feature_names(),
        "hog": hog_feature_names(),
    }
    blocks: dict[str, list[np.ndarray]] = {key: [] for key in feature_names}
    labels: list[str] = []
    image_paths: list[str] = []
    start = time.perf_counter()

    for index, record in enumerate(selected, start=1):
        prepared = preprocess_image(record.path)
        for feature_set in blocks:
            vector, names = extract_feature_set(prepared, feature_set)  # type: ignore[arg-type]
            if names != feature_names[feature_set] or not np.isfinite(vector).all():
                raise ValueError(f"Invalid {feature_set} feature vector for {record.relative_path}")
            blocks[feature_set].append(vector)
        labels.append(record.label)
        image_paths.append(record.relative_path)
        if index % 250 == 0 or index == len(selected):
            elapsed = time.perf_counter() - start
            print(f"Images traitées: {index}/{len(selected)} ({elapsed:.1f} s)")

    matrices = {f"X_{key}": np.stack(vectors).astype(np.float32, copy=False) for key, vectors in blocks.items()}
    matrices["X_combined"] = np.concatenate((matrices["X_color"], matrices["X_lbp"], matrices["X_hog"]), axis=1)
    matrices["y"] = np.asarray(labels, dtype="U32")
    matrices["image_paths"] = np.asarray(image_paths, dtype="U128")
    np.savez_compressed(output_path, **matrices)

    all_names = feature_names["color"] + feature_names["lbp"] + feature_names["hog"]
    manifest = {
        "dataset": "RealWaste",
        "source": "Hugging Face mirror; metadata and class counts matched to UCI publication",
        "labeled_image_count": len(selected),
        "classes": list(CLASS_NAMES),
        "image_size": list(IMAGE_SIZE),
        "feature_dtype": "float32",
        "feature_sets": {
            "color": {"shape": list(matrices["X_color"].shape), "columns": feature_names["color"]},
            "lbp": {"shape": list(matrices["X_lbp"].shape), "columns": feature_names["lbp"]},
            "hog": {"shape": list(matrices["X_hog"].shape), "columns": feature_names["hog"]},
            "combined": {"shape": list(matrices["X_combined"].shape), "columns": all_names},
        },
        "arrays": {
            "y": "Class label aligned row-by-row with each X matrix",
            "image_paths": "Dataset-relative image path aligned row-by-row with each X matrix",
        },
        "parameters": {
            "color_histogram_bins_per_channel": 8,
            "lbp": {"points": 8, "radius": 1, "method": "uniform", "normalized_histogram_bins": 10},
            "hog": {"orientations": 9, "pixels_per_cell": [8, 8], "cells_per_block": [2, 2], "block_norm": "L2-Hys"},
        },
        "class_counts_in_output": dict(Counter(labels)),
    }
    manifest_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")

    print(f"\nSource images: {len(selected)}")
    print(f"Matrices written: {output_path}")
    print(f"Manifest written: {manifest_path}")
    for name, matrix in matrices.items():
        print(f"  {name}: shape={matrix.shape}, dtype={matrix.dtype}")
    print(f"All numeric feature matrices finite: {all(np.isfinite(matrices[key]).all() for key in ('X_color', 'X_lbp', 'X_hog', 'X_combined'))}")
    print(f"Elapsed extraction time: {time.perf_counter() - start:.2f} s")


if __name__ == "__main__":
    main()
