
from __future__ import annotations

import hashlib
import io
import zipfile
from collections import Counter, defaultdict
from pathlib import Path
from typing import Callable

import matplotlib.pyplot as plt
import pandas as pd
from PIL import Image, UnidentifiedImageError

ROOT = Path(__file__).resolve().parents[1]
ARCHIVE = ROOT / "data" / "raw" / "realwaste.zip"
HF_DIR = ROOT / "data" / "raw" / "realwaste-hf"
REPORTS = ROOT / "reports"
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
EXPECTED_CLASSES = set(PUBLISHED_COUNTS)
IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def label_from_path(path: Path) -> str | None:
    """Read the class from a class folder or the HF mirror's '<class>_<n>.jpg' name."""
    if path.parent.name in EXPECTED_CLASSES:
        return path.parent.name
    for label in sorted(EXPECTED_CLASSES, key=len, reverse=True):
        prefix = f"{label}_"
        if path.stem.startswith(prefix) and path.stem[len(prefix):].isdigit():
            return label
    return None


def analyze_records(
    records: list[tuple[str, str | None, object]], read_bytes: Callable[[object], bytes], source: str
) -> None:
    REPORTS.mkdir(parents=True, exist_ok=True)
    class_files: dict[str, list[tuple[str, object]]] = defaultdict(list)
    unexpected: list[str] = []
    for name, label, record in records:
        if label in EXPECTED_CLASSES:
            class_files[label].append((name, record))
        else:
            unexpected.append(name)

    recognized_count = sum(map(len, class_files.values()))
    if recognized_count < EXPECTED_IMAGE_COUNT:
        recovery = (
            "Continue the Hugging Face download with: git -C data/raw/realwaste-hf lfs pull"
            if source == "Hugging Face mirror"
            else "Ensure the complete UCI ZIP has finished downloading."
        )
        raise SystemExit(
            f"Only {recognized_count} labeled images were found; expected {EXPECTED_IMAGE_COUNT}.\n{recovery}"
        )

    unreadable: list[str] = []
    dimensions: Counter[tuple[int, int]] = Counter()
    exact_hashes: dict[str, list[str]] = defaultdict(list)
    samples: dict[str, list[Image.Image]] = defaultdict(list)
    for label in sorted(class_files):
        for name, record in sorted(class_files[label], key=lambda item: item[0]):
            raw = read_bytes(record)
            exact_hashes[hashlib.sha256(raw).hexdigest()].append(name)
            try:
                with Image.open(io.BytesIO(raw)) as image:
                    image.verify()
                with Image.open(io.BytesIO(raw)) as image:
                    dimensions[image.size] += 1
                    if len(samples[label]) < 3:
                        samples[label].append(image.convert("RGB").copy())
            except (UnidentifiedImageError, OSError, ValueError):
                unreadable.append(name)

    counts = pd.Series({label: len(class_files.get(label, [])) for label in sorted(EXPECTED_CLASSES)}, name="images")
    counts.to_csv(REPORTS / "class_distribution.csv", header=True)
    ax = counts.sort_values(ascending=False).plot.bar(color="#31856f", figsize=(10, 5))
    ax.set(title="RealWaste image count by class", xlabel="Class", ylabel="Images")
    ax.tick_params(axis="x", labelrotation=35)
    plt.tight_layout()
    plt.savefig(REPORTS / "class_distribution.png", dpi=160)
    plt.close()

    sample_rows = [(label, image) for label in sorted(samples) for image in samples[label]]
    if sample_rows:
        columns = 3
        rows = (len(sample_rows) + columns - 1) // columns
        fig, axes = plt.subplots(rows, columns, figsize=(10, 3.3 * rows), squeeze=False)
        for ax, (label, image) in zip(axes.flat, sample_rows):
            ax.imshow(image)
            ax.set_title(label)
            ax.axis("off")
        for ax in list(axes.flat)[len(sample_rows):]:
            ax.axis("off")
        fig.suptitle("RealWaste sample images (up to three per class)")
        fig.tight_layout()
        fig.savefig(REPORTS / "sample_grid.png", dpi=160)
        plt.close(fig)

    duplicates = [paths for paths in exact_hashes.values() if len(paths) > 1]
    print(f"Dataset source: {source}")
    print(f"Image files found: {len(records)}")
    print(f"Labeled class folders/classes found: {sum(count > 0 for count in counts)} / {len(EXPECTED_CLASSES)}")
    print("Counts by class:")
    print(counts.to_string())
    print(f"Total across expected classes: {int(counts.sum())}")
    print(f"Class counts match UCI's published counts: {counts.to_dict() == PUBLISHED_COUNTS}")
    print(f"Unexpected image paths: {len(unexpected)}")
    print(f"Unreadable images: {len(unreadable)}")
    print(f"Exact duplicate groups (SHA-256): {len(duplicates)}")
    print(f"Image dimensions (width, height): {dimensions.most_common(10)}")
    if unexpected:
        print("Unexpected examples:", unexpected[:10])
    if unreadable:
        print("Unreadable examples:", unreadable[:10])
    if duplicates:
        print("Duplicate examples:", duplicates[:3])
    print(f"Reports written to: {REPORTS}")


def main() -> None:
    REPORTS.mkdir(parents=True, exist_ok=True)
    if HF_DIR.is_dir():
        paths = []
        for path in HF_DIR.rglob("*"):
            if not path.is_file() or ".git" in path.relative_to(HF_DIR).parts:
                continue
            if path.suffix.lower() in IMAGE_SUFFIXES:
                paths.append(path)
                continue
            # Catch mislabeled image files in the mirror (for example, a JPEG named readme.md).
            try:
                with Image.open(path) as image:
                    image.verify()
                paths.append(path)
            except (UnidentifiedImageError, OSError, ValueError):
                continue
        paths.sort()
        records = [(str(path.relative_to(HF_DIR)), label_from_path(path), path) for path in paths]
        analyze_records(records, lambda path: Path(path).read_bytes(), "Hugging Face mirror")
        return

    if not ARCHIVE.is_file():
        raise SystemExit(
            f"Dataset not found. Clone the mirror into {HF_DIR} or save the UCI archive to {ARCHIVE}."
        )
    try:
        archive = zipfile.ZipFile(ARCHIVE)
    except zipfile.BadZipFile:
        raise SystemExit(
            f"The dataset file is not a complete ZIP archive: {ARCHIVE}\n"
            "The download may have been interrupted. Download the full archive, then run this script again."
        ) from None

    with archive:
        infos = [
            info for info in archive.infolist()
            if not info.is_dir() and Path(info.filename).suffix.lower() in IMAGE_SUFFIXES
        ]
        records = [(info.filename, label_from_path(Path(info.filename)), info) for info in infos]
        analyze_records(records, lambda info: archive.read(info), "UCI archive")


if __name__ == "__main__":
    main()
