"""Dataset path and label discovery for the inspected RealWaste mirror."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_IMAGE_ROOT = ROOT / "data" / "raw" / "realwaste-hf"
CLASS_NAMES = (
    "Cardboard", "Food Organics", "Glass", "Metal", "Miscellaneous Trash",
    "Paper", "Plastic", "Textile Trash", "Vegetation",
)
IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


@dataclass(frozen=True)
class ImageRecord:
    """A labeled image and its stable path relative to the dataset root."""

    path: Path
    relative_path: str
    label: str


def label_from_path(path: Path) -> str | None:
    """Read a class from a class directory or the mirror's ``<class>_<n>.jpg`` name."""
    if path.parent.name in CLASS_NAMES:
        return path.parent.name
    for label in sorted(CLASS_NAMES, key=len, reverse=True):
        prefix = f"{label}_"
        if path.stem.startswith(prefix) and path.stem[len(prefix):].isdigit():
            return label
    return None


def discover_labeled_images(image_root: Path = DEFAULT_IMAGE_ROOT) -> list[ImageRecord]:
    """Return labeled image files in deterministic class and numeric filename order."""
    image_root = Path(image_root)
    if not image_root.is_dir():
        raise FileNotFoundError(f"RealWaste image directory not found: {image_root}")

    records: list[ImageRecord] = []
    for path in image_root.rglob("*"):
        relative = path.relative_to(image_root)
        if not path.is_file() or ".git" in relative.parts or path.suffix.lower() not in IMAGE_SUFFIXES:
            continue
        label = label_from_path(path)
        if label is not None:
            records.append(ImageRecord(path, relative.as_posix(), label))

    order = {label: index for index, label in enumerate(CLASS_NAMES)}

    def sort_key(record: ImageRecord) -> tuple[int, int, str]:
        suffix = record.path.stem.rsplit("_", 1)[-1]
        numeric_index = int(suffix) if suffix.isdigit() else -1
        return order[record.label], numeric_index, record.relative_path.casefold()

    return sorted(records, key=sort_key)
