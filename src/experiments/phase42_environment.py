"""Exact runtime checks for the Phase 4.2 Colab migration."""

from __future__ import annotations

import importlib.metadata
import platform
from pathlib import Path


def read_exact_lock(lock_path: Path) -> dict[str, str]:
    requirements: dict[str, str] = {}
    for line in Path(lock_path).read_text(encoding="utf-8").splitlines():
        stripped = line.strip()
        if not stripped or stripped.startswith("#"):
            continue
        if "==" not in stripped:
            raise ValueError(f"Lock entry must use exact == pinning: {stripped}")
        name, version = stripped.split("==", maxsplit=1)
        requirements[name.strip()] = version.strip()
    if not requirements:
        raise ValueError("Dependency lock contains no exact package pins.")
    return requirements


def validate_runtime(lock_path: Path, python_version_path: Path) -> dict[str, object]:
    expected_python = Path(python_version_path).read_text(encoding="utf-8").strip()
    actual_python = platform.python_version()
    packages = read_exact_lock(lock_path)
    actual_packages: dict[str, str | None] = {}
    mismatches: dict[str, dict[str, str | None]] = {}
    for name, expected in packages.items():
        try:
            actual = importlib.metadata.version(name)
        except (importlib.metadata.PackageNotFoundError, OSError, ValueError):
            actual = None
        actual_packages[name] = actual
        if actual != expected:
            mismatches[name] = {"expected": expected, "actual": actual}
    if actual_python != expected_python or mismatches:
        raise RuntimeError(
            f"Phase 4.2 runtime mismatch: Python expected {expected_python}, found {actual_python}; "
            f"package mismatches: {mismatches}. Install nothing automatically; choose a reviewed runtime."
        )
    return {"python": actual_python, "packages": actual_packages}
