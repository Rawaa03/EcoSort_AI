"""Shared labels and return types for explicit, single-image inference."""

from dataclasses import dataclass


CLASS_NAMES = (
    "Cardboard",
    "Food Organics",
    "Glass",
    "Metal",
    "Miscellaneous Trash",
    "Paper",
    "Plastic",
    "Textile Trash",
    "Vegetation",
)


@dataclass(frozen=True, slots=True)
class ClassPrediction:
    """One predicted class; scores are present only when the model supplies them."""

    label: str
    class_order: tuple[str, ...]
    scores: tuple[float, ...] | None = None
