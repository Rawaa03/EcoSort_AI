"""Append-only, checksummed snapshots for resumable Phase 4.2 runs."""

from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
from typing import Any


def stable_digest(value: Any) -> str:
    payload = json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


class CheckpointStore:
    """Store immutable snapshots; incomplete or corrupt snapshots are ignored."""

    def __init__(self, directory: Path, signature: dict[str, Any], *, resume: bool) -> None:
        self.directory = Path(directory)
        self.directory.mkdir(parents=True, exist_ok=True)
        self.signature = dict(signature)
        self.signature_sha256 = stable_digest(signature)
        snapshots = sorted(self.directory.glob("checkpoint-*.json"))
        if snapshots and not resume:
            raise FileExistsError("Checkpoint files already exist; choose resume explicitly.")
        if resume and not snapshots:
            raise FileNotFoundError("Resume requested but no checkpoint snapshot exists.")
        self.state: dict[str, Any] = {
            "schema_version": "phase42-checkpoint-v1",
            "signature": self.signature,
            "signature_sha256": self.signature_sha256,
            "completed": {},
        }
        if resume:
            self.state = self._load_latest_valid(snapshots)
        self.sequence = max((self._sequence(path) for path in snapshots), default=0)

    @staticmethod
    def _sequence(path: Path) -> int:
        try:
            return int(path.stem.removeprefix("checkpoint-"))
        except ValueError:
            return 0

    def _load_latest_valid(self, snapshots: list[Path]) -> dict[str, Any]:
        for path in sorted(snapshots, key=self._sequence, reverse=True):
            marker = path.with_suffix(".sha256")
            if not marker.is_file():
                continue
            digest = hashlib.sha256(path.read_bytes()).hexdigest()
            if marker.read_text(encoding="ascii").strip() != digest:
                continue
            state = json.loads(path.read_text(encoding="utf-8"))
            if (state.get("schema_version") != "phase42-checkpoint-v1" or
                    state.get("signature_sha256") != self.signature_sha256 or
                    state.get("signature") != self.signature):
                raise ValueError("Checkpoint protocol, source package, or runtime signature differs.")
            if not isinstance(state.get("completed"), dict):
                raise ValueError("Checkpoint state is malformed.")
            return state
        raise ValueError("No complete, checksummed checkpoint snapshot is available.")

    def commit(self, event_key: str, event_value: Any) -> None:
        """Commit one completed unit of work without replacing prior snapshots."""
        if event_key in self.state["completed"]:
            raise ValueError(f"Checkpoint event already exists: {event_key}")
        self.state["completed"][event_key] = event_value
        next_sequence = self.sequence + 1
        target = self.directory / f"checkpoint-{next_sequence:04d}.json"
        marker = target.with_suffix(".sha256")
        temporary = self.directory / f".{target.name}.partial"
        if target.exists() or marker.exists() or temporary.exists():
            del self.state["completed"][event_key]
            raise FileExistsError("Checkpoint destination exists; refusing to overwrite it.")
        payload = (json.dumps(self.state, ensure_ascii=False, sort_keys=True, separators=(",", ":")) + "\n").encode("utf-8")
        digest = hashlib.sha256(payload).hexdigest()
        try:
            with temporary.open("xb") as stream:
                stream.write(payload)
                stream.flush()
                os.fsync(stream.fileno())
            os.replace(temporary, target)
            with marker.open("x", encoding="ascii", newline="\n") as stream:
                stream.write(digest + "\n")
                stream.flush()
                os.fsync(stream.fileno())
        except Exception:
            temporary.unlink(missing_ok=True)
            del self.state["completed"][event_key]
            raise
        self.sequence = next_sequence

