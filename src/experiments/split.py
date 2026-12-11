"""Create and persist the single stratified train/test split."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from sklearn.model_selection import train_test_split

SEED = 42
TEST_SIZE = 0.20


def make_split(labels: np.ndarray, test_size: float = TEST_SIZE, seed: int = SEED) -> tuple[np.ndarray, np.ndarray]:
    indices = np.arange(len(labels))
    train_idx, test_idx = train_test_split(
        indices, test_size=test_size, random_state=seed, stratify=labels
    )
    if np.intersect1d(train_idx, test_idx).size or len(np.unique(np.concatenate((train_idx, test_idx)))) != len(labels):
        raise RuntimeError("Train/test split contains overlap or omitted rows.")
    return train_idx, test_idx


def save_split(train_idx: np.ndarray, test_idx: np.ndarray, output_dir: Path, n_samples: int) -> None:
    """Save indices and split metadata; refuse to silently replace prior artifacts."""
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    index_path, metadata_path = output_dir / "split_indices.npz", output_dir / "split_metadata.json"
    if index_path.exists() or metadata_path.exists():
        raise FileExistsError(f"Split artifacts already exist in {output_dir}; move them or choose --overwrite.")
    np.savez_compressed(index_path, train_idx=train_idx, test_idx=test_idx)
    metadata_path.write_text(json.dumps({"seed": SEED, "test_size": TEST_SIZE, "n_samples": n_samples,
                                         "train_count": len(train_idx), "test_count": len(test_idx)}, indent=2), encoding="utf-8")
