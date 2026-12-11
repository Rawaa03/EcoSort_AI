"""Explicit record structures for the Improvement Study data boundary."""

from dataclasses import dataclass
from pathlib import Path
from typing import Sequence


@dataclass(frozen=True, slots=True)
class DataRecord:
    """One explicitly selected image record; constructing it performs no I/O."""

    image_path: Path | str
    label: str
    sample_id: str
    partition: str


@dataclass(frozen=True, slots=True)
class DatasetSplit:
    """Training and validation records supplied by the caller."""

    training_records: Sequence[DataRecord]
    validation_records: Sequence[DataRecord]

    def __post_init__(self) -> None:
        # Freeze caller-provided lists so the validated split cannot be mutated
        # accidentally through the original list references.
        object.__setattr__(self, "training_records", tuple(self.training_records))
        object.__setattr__(self, "validation_records", tuple(self.validation_records))
