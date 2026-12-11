"""Controlled nested-CV runner for Phase 4.2.

This module defines the experiment but does nothing at import time. The real
runner requires an explicit CLI confirmation and is deliberately not called by
the implementation tests.
"""

from __future__ import annotations

import argparse
import gc
import hashlib
import json
import multiprocessing as mp
import os
import platform
import shutil
import sys
import time
import ctypes
import uuid
if os.name == "nt":
    import ctypes.wintypes
from dataclasses import dataclass
from importlib import metadata as importlib_metadata
from pathlib import Path
from typing import Any
from datetime import datetime, timezone

import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.metrics import (accuracy_score, f1_score, precision_recall_fscore_support)
from sklearn.model_selection import StratifiedKFold
from threadpoolctl import threadpool_limits

from src.data_catalog import CLASS_NAMES, DEFAULT_IMAGE_ROOT
from src.experiments.phase42_config import (
    INNER_FOLDS, MAX_ARTIFACT_CACHE_MB, MIN_C_FREE_GB,
    MIN_D_FREE_GB, OUTER_FOLDS, PILOT_LARGEST_TRAIN_FOLD, PILOT_MAX_IMAGES,
    PILOT_MAX_SECONDS, PILOT_MAX_PROJECTED_FIT_SECONDS,
    PILOT_MIN_AVAILABLE_RAM_GB, PILOT_STOP_AVAILABLE_RAM_GB,
    PILOT_STOP_PROCESS_RSS_GB, PHASE42_PROTOCOL_VERSION, SEED,
    build_pipeline, candidate_budget, eligible_candidates, fit_accounting, select_outer_fold_winner,
    select_within_one_se,
)
from src.experiments.phase42_feature_adapter import extract_record_features
from src.experiments.train_only_package import (
    TrainingRecord, extract_and_validate_train_only_package,
)
from src.experiments.phase42_checkpoint import CheckpointStore, stable_digest
from src.experiments.phase42_environment import validate_runtime

ROOT = Path(__file__).resolve().parents[2]
RESULTS_DIR = ROOT / "results" / "phase4_2_colab"
REPORTS_DIR = ROOT / "reports" / "phase4_2_colab"
FEATURE_DIMENSIONS = {"color": 60, "color_lbp": 70, "combined": 4426,
                      "color_hog": 4416}
MIN_COLAB_DISK_GB = 5.0
DEFAULT_RUNTIME_TEMP = Path("/content/ecosort_phase42_runtime")


@dataclass(frozen=True)
class PilotMonitorResult:
    result: dict[str, Any] | None
    reason: str | None
    elapsed_seconds: float
    worker_started: bool
    fit_started: bool
    fit_completed: bool
    fit_seconds: float | None
    exit_code: int | None


@dataclass(frozen=True)
class PilotOutcome:
    status: str
    reason: str
    worker_started: bool
    fit_started: bool
    fit_completed: bool
    elapsed_seconds: float | None = None
    fit_seconds: float | None = None
    projected_fit_seconds: float | None = None


def _installed_ram_bytes() -> int | None:
    """Return installed physical memory when the OS exposes it safely."""
    try:
        if os.name == "nt":
            class MemoryStatus(ctypes.Structure):
                _fields_ = [("dwLength", ctypes.wintypes.DWORD),
                            ("dwMemoryLoad", ctypes.wintypes.DWORD),
                            ("ullTotalPhys", ctypes.c_ulonglong),
                            ("ullAvailPhys", ctypes.c_ulonglong),
                            ("ullTotalPageFile", ctypes.c_ulonglong),
                            ("ullAvailPageFile", ctypes.c_ulonglong),
                            ("ullTotalVirtual", ctypes.c_ulonglong),
                            ("ullAvailVirtual", ctypes.c_ulonglong),
                            ("ullAvailExtendedVirtual", ctypes.c_ulonglong)]
            status = MemoryStatus()
            status.dwLength = ctypes.sizeof(status)
            kernel32 = ctypes.WinDLL("kernel32.dll", use_last_error=True)
            kernel32.GlobalMemoryStatusEx.argtypes = [ctypes.POINTER(MemoryStatus)]
            kernel32.GlobalMemoryStatusEx.restype = ctypes.wintypes.BOOL
            if kernel32.GlobalMemoryStatusEx(ctypes.byref(status)):
                return int(status.ullTotalPhys)
            return None
        pages = os.sysconf("SC_PHYS_PAGES")
        page_size = os.sysconf("SC_PAGE_SIZE")
        return int(pages * page_size)
    except (AttributeError, OSError, TypeError, ValueError):
        return None


def _cgroup_memory_limit_and_usage() -> tuple[int | None, int | None]:
    """Read Linux container memory limits (cgroup v2 then v1), if available."""
    candidates = (
        (Path("/sys/fs/cgroup/memory.max"), Path("/sys/fs/cgroup/memory.current")),
        (Path("/sys/fs/cgroup/memory/memory.limit_in_bytes"),
         Path("/sys/fs/cgroup/memory/memory.usage_in_bytes")),
    )
    for limit_path, usage_path in candidates:
        try:
            raw_limit = limit_path.read_text(encoding="ascii").strip()
            usage = int(usage_path.read_text(encoding="ascii").strip())
            if raw_limit == "max":
                return None, usage
            limit = int(raw_limit)
            # cgroup v1 uses a huge sentinel for an unlimited cgroup.
            if limit >= 1 << 60:
                return None, usage
            return limit, usage
        except (OSError, ValueError):
            continue
    return None, None


def _package_version(distribution: str) -> str | None:
    try:
        return importlib_metadata.version(distribution)
    except (importlib_metadata.PackageNotFoundError, OSError, ValueError):
        return None


def _safe_value(function: Any) -> Any:
    try:
        value = function()
        return value if value not in ("", None) else None
    except (OSError, RuntimeError, TypeError, ValueError):
        return None


def collect_environment_metadata(pilot_status: str, pilot_reason: str) -> dict[str, Any]:
    """Collect lightweight reproducibility details without reading project data."""
    ram_bytes = _installed_ram_bytes()
    processor = _safe_value(platform.processor) or os.environ.get("PROCESSOR_IDENTIFIER") or None
    thread_names = ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
                    "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS")
    return {
        "protocol_version": PHASE42_PROTOCOL_VERSION,
        "random_seed": SEED,
        "os": {"system": _safe_value(platform.system),
               "release": _safe_value(platform.release),
               "version": _safe_value(platform.version),
               "platform": _safe_value(platform.platform),
               "machine": _safe_value(platform.machine)},
        "python_version": _safe_value(platform.python_version),
        "packages": {"numpy": np.__version__,
                     "pandas": _package_version("pandas"),
                     "scikit_learn": _package_version("scikit-learn"),
                     "scikit_image": _package_version("scikit-image"),
                     "scipy": _package_version("scipy"),
                     "pillow": _package_version("Pillow"),
                     "joblib": _package_version("joblib"),
                     "threadpoolctl": _package_version("threadpoolctl")},
        "cpu": {"processor": processor, "logical_cpu_count": _safe_value(os.cpu_count)},
        "installed_ram_bytes": ram_bytes,
        "installed_ram_gib": round(ram_bytes / 1024**3, 3) if ram_bytes is not None else None,
        "runtime_memory_limit_bytes": _cgroup_memory_limit_and_usage()[0],
        "configured_numerical_library_thread_limits": {
            name: os.environ.get(name) for name in thread_names},
        "pilot_status": pilot_status,
        "pilot_reason": pilot_reason,
    }


def configure_d_storage() -> dict[str, str]:
    """Route caches to the selected run's runtime-local scratch area."""
    runtime_root = Path(os.environ.get("ECOSORT_PHASE42_RUNTIME_DIR", str(DEFAULT_RUNTIME_TEMP))).resolve()
    locations = {
        "TEMP": runtime_root / "tmp", "TMP": runtime_root / "tmp",
        "TMPDIR": runtime_root / "tmp", "JOBLIB_TEMP_FOLDER": runtime_root / "joblib_tmp",
        "PYTHONPYCACHEPREFIX": runtime_root / "pycache", "MPLCONFIGDIR": runtime_root / "mplconfig",
        "XDG_CACHE_HOME": runtime_root / "cache",
    }
    for name, path in locations.items():
        path.mkdir(parents=True, exist_ok=True)
        os.environ[name] = str(path)
    for name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
                 "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
        os.environ[name] = "1"
    import tempfile
    tempfile.tempdir = str(locations["TEMP"])
    if sys.pycache_prefix is not None and os.name == "nt" and not Path(sys.pycache_prefix).resolve().is_relative_to(runtime_root):
        raise RuntimeError("Python bytecode cache is outside the configured Phase 4.2 runtime directory.")
    return {name: str(path) for name, path in locations.items()}


def check_disk_space(platform_name: str | None = None, runtime_root: Path | None = None,
                     disk_usage: Any | None = None) -> dict[str, float]:
    """Check Windows C:/D: or Colab's local runtime disk without fake drive paths."""
    gib = 1024**3
    platform_name = os.name if platform_name is None else platform_name
    disk_usage = shutil.disk_usage if disk_usage is None else disk_usage
    if platform_name == "nt":
        c_free = disk_usage(Path("C:/")).free / gib
        d_free = disk_usage(Path("D:/")).free / gib
        if c_free < MIN_C_FREE_GB:
            raise RuntimeError(f"Phase 4.2 stopped: C: has {c_free:.2f} GiB free; minimum is 2 GiB.")
        if d_free < MIN_D_FREE_GB:
            raise RuntimeError(f"Phase 4.2 stopped: D: has {d_free:.2f} GiB free; minimum is 5 GiB.")
        return {"C_free_gb": round(c_free, 3), "D_free_gb": round(d_free, 3)}
    runtime_root = Path(runtime_root or os.environ.get("ECOSORT_PHASE42_RUNTIME_DIR", str(DEFAULT_RUNTIME_TEMP)))
    runtime_root.mkdir(parents=True, exist_ok=True)
    runtime_free = disk_usage(runtime_root).free / gib
    if runtime_free < MIN_COLAB_DISK_GB:
        raise RuntimeError(f"Phase 4.2 stopped: Colab runtime disk has {runtime_free:.2f} GiB free; minimum is 5 GiB.")
    return {"runtime_free_gb": round(runtime_free, 3)}


def _pilot_disk_values(disks: dict[str, float]) -> tuple[float, float]:
    """Return the two legacy guard inputs using actual platform storage values."""
    if os.name == "nt":
        return disks["C_free_gb"], disks["D_free_gb"]
    runtime_free = disks["runtime_free_gb"]
    # Colab has one runtime volume; the same measured free space satisfies both
    # legacy lower-bound checks without pretending C:/D: exist.
    return runtime_free, runtime_free


def memory_status() -> tuple[float, float]:
    """Return (system available GiB, process RSS GiB); fail closed if unavailable."""
    gib = 1024**3
    if os.name == "nt":
        class MemoryStatus(ctypes.Structure):
            _fields_ = [("dwLength", ctypes.wintypes.DWORD),
                        ("dwMemoryLoad", ctypes.wintypes.DWORD),
                        ("ullTotalPhys", ctypes.c_ulonglong),
                        ("ullAvailPhys", ctypes.c_ulonglong),
                        ("ullTotalPageFile", ctypes.c_ulonglong),
                        ("ullAvailPageFile", ctypes.c_ulonglong),
                        ("ullTotalVirtual", ctypes.c_ulonglong),
                        ("ullAvailVirtual", ctypes.c_ulonglong),
                        ("ullAvailExtendedVirtual", ctypes.c_ulonglong)]
        status = MemoryStatus()
        status.dwLength = ctypes.sizeof(status)
        kernel32 = ctypes.WinDLL("kernel32.dll", use_last_error=True)
        kernel32.GlobalMemoryStatusEx.argtypes = [ctypes.POINTER(MemoryStatus)]
        kernel32.GlobalMemoryStatusEx.restype = ctypes.wintypes.BOOL
        if not kernel32.GlobalMemoryStatusEx(ctypes.byref(status)):
            raise RuntimeError("Windows system RAM telemetry failed.")
        class ProcessMemoryCounters(ctypes.Structure):
            _fields_ = [("cb", ctypes.wintypes.DWORD), ("PageFaultCount", ctypes.wintypes.DWORD),
                        ("PeakWorkingSetSize", ctypes.c_size_t), ("WorkingSetSize", ctypes.c_size_t),
                        ("QuotaPeakPagedPoolUsage", ctypes.c_size_t), ("QuotaPagedPoolUsage", ctypes.c_size_t),
                        ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t), ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
                        ("PagefileUsage", ctypes.c_size_t), ("PeakPagefileUsage", ctypes.c_size_t)]
        counters = ProcessMemoryCounters()
        counters.cb = ctypes.sizeof(counters)
        kernel32.GetCurrentProcess.restype = ctypes.wintypes.HANDLE
        process = kernel32.GetCurrentProcess()
        psapi = ctypes.WinDLL("Psapi.dll", use_last_error=True)
        psapi.GetProcessMemoryInfo.argtypes = [ctypes.wintypes.HANDLE,
                                               ctypes.POINTER(ProcessMemoryCounters),
                                               ctypes.wintypes.DWORD]
        psapi.GetProcessMemoryInfo.restype = ctypes.wintypes.BOOL
        if not psapi.GetProcessMemoryInfo(process, ctypes.byref(counters), counters.cb):
            raise RuntimeError("Windows process RSS telemetry failed.")
        return status.ullAvailPhys / gib, counters.WorkingSetSize / gib
    try:
        import resource
        page_size = os.sysconf("SC_PAGE_SIZE")
        try:
            mem_available_kib = next(
                int(line.split()[1]) for line in Path("/proc/meminfo").read_text(encoding="ascii").splitlines()
                if line.startswith("MemAvailable:")
            )
            host_available = mem_available_kib * 1024
        except (OSError, StopIteration, ValueError, IndexError):
            host_available = int(os.sysconf("SC_AVPHYS_PAGES") * page_size)
        cgroup_limit, cgroup_usage = _cgroup_memory_limit_and_usage()
        if cgroup_limit is not None and cgroup_usage is not None:
            available_bytes = min(host_available, max(0, cgroup_limit - cgroup_usage))
        else:
            available_bytes = host_available
        rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        rss_gib = rss / gib if sys.platform == "darwin" else rss * 1024 / gib
        return available_bytes / gib, rss_gib
    except (ImportError, OSError, ValueError, AttributeError) as exc:
        raise RuntimeError("RAM telemetry is unavailable; failing closed before HOG pilot.") from exc


def process_rss_gb(pid: int) -> float:
    """Read one worker's resident working set without importing a new dependency."""
    gib = 1024**3
    if os.name == "nt":
        PROCESS_QUERY_INFORMATION = 0x0400
        PROCESS_VM_READ = 0x0010
        kernel32 = ctypes.WinDLL("kernel32.dll", use_last_error=True)
        kernel32.OpenProcess.argtypes = [ctypes.wintypes.DWORD, ctypes.wintypes.BOOL,
                                         ctypes.wintypes.DWORD]
        kernel32.OpenProcess.restype = ctypes.wintypes.HANDLE
        kernel32.CloseHandle.argtypes = [ctypes.wintypes.HANDLE]
        kernel32.CloseHandle.restype = ctypes.wintypes.BOOL
        process = kernel32.OpenProcess(PROCESS_QUERY_INFORMATION | PROCESS_VM_READ, False, int(pid))
        if not process:
            raise RuntimeError(f"Cannot inspect pilot process memory for PID {pid}.")
        try:
            class ProcessMemoryCounters(ctypes.Structure):
                _fields_ = [("cb", ctypes.wintypes.DWORD), ("PageFaultCount", ctypes.wintypes.DWORD),
                            ("PeakWorkingSetSize", ctypes.c_size_t), ("WorkingSetSize", ctypes.c_size_t),
                            ("QuotaPeakPagedPoolUsage", ctypes.c_size_t), ("QuotaPagedPoolUsage", ctypes.c_size_t),
                            ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t), ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
                            ("PagefileUsage", ctypes.c_size_t), ("PeakPagefileUsage", ctypes.c_size_t)]
            counters = ProcessMemoryCounters()
            counters.cb = ctypes.sizeof(counters)
            psapi = ctypes.WinDLL("Psapi.dll", use_last_error=True)
            psapi.GetProcessMemoryInfo.argtypes = [ctypes.wintypes.HANDLE,
                                                   ctypes.POINTER(ProcessMemoryCounters),
                                                   ctypes.wintypes.DWORD]
            psapi.GetProcessMemoryInfo.restype = ctypes.wintypes.BOOL
            if not psapi.GetProcessMemoryInfo(process, ctypes.byref(counters), counters.cb):
                raise RuntimeError(f"Cannot read pilot process memory for PID {pid}.")
            return counters.WorkingSetSize / gib
        finally:
            kernel32.CloseHandle(process)
    statm = Path(f"/proc/{int(pid)}/statm")
    try:
        resident_pages = int(statm.read_text(encoding="ascii").split()[1])
        return resident_pages * os.sysconf("SC_PAGE_SIZE") / gib
    except (OSError, ValueError, IndexError) as exc:
        raise RuntimeError(f"Cannot inspect pilot process memory for PID {pid}.") from exc


def pilot_eligibility(c_free_gb: float, d_free_gb: float, available_ram_gb: float,
                      cache_size_mb: float = 0.0) -> tuple[bool, str]:
    """Pure guard used before any pilot extraction or fit; pilot itself is not run here."""
    if c_free_gb < MIN_C_FREE_GB or d_free_gb < MIN_D_FREE_GB:
        return False, "disk threshold failed"
    if available_ram_gb < PILOT_MIN_AVAILABLE_RAM_GB:
        return False, "less than 3 GB available RAM before pilot"
    if cache_size_mb > MAX_ARTIFACT_CACHE_MB:
        return False, "Phase 4.2 cache/output budget exceeds 500 MB"
    return True, "eligible for the separately approved 500-image HOG pilot"


def phase42_disk_usage_mb() -> float:
    """Current Phase 4.2 result/report/cache footprint; older phases are excluded."""
    total = 0
    for folder in (RESULTS_DIR, REPORTS_DIR):
        if folder.exists():
            total += sum(item.stat().st_size for item in folder.rglob("*") if item.is_file())
    return total / (1024**2)


def pilot_passes(observed_fit_seconds: float, pilot_seconds: float,
                 available_ram_gb: float, process_rss_gb: float,
                 c_free_gb: float, d_free_gb: float) -> tuple[bool, str, float]:
    """Evaluate pilot cutoffs after a pilot; does not perform extraction or fitting."""
    projected = float(observed_fit_seconds) * (PILOT_LARGEST_TRAIN_FOLD / PILOT_MAX_IMAGES) * 2
    if pilot_seconds > PILOT_MAX_SECONDS:
        return False, "15-minute pilot wall-clock limit exceeded", projected
    if projected > PILOT_MAX_PROJECTED_FIT_SECONDS:
        return False, "projected largest-fold fit exceeds 60 seconds", projected
    if (available_ram_gb < PILOT_STOP_AVAILABLE_RAM_GB or
            process_rss_gb >= PILOT_STOP_PROCESS_RSS_GB):
        return False, "RAM stop threshold reached", projected
    if c_free_gb < MIN_C_FREE_GB or d_free_gb < MIN_D_FREE_GB:
        return False, "disk stop threshold reached", projected
    return True, "pilot passed", projected


def _hog_pilot_worker(records_payload: list[tuple[str, str]], connection: Any) -> None:
    """Child process: extract up to 500 approved train rows and fit one pilot SGD."""
    fit_started = False
    try:
        rows: list[np.ndarray] = []
        labels: list[str] = []
        extraction_start = time.perf_counter()
        for path, label in records_payload[:PILOT_MAX_IMAGES]:
            record = type("PilotRecord", (), {"path": Path(path), "label": label})()
            vector, _ = extract_record_features(record, "color_hog")
            rows.append(vector)
            labels.append(label)
        extraction_seconds = time.perf_counter() - extraction_start
        X = np.vstack(rows).astype(np.float32, copy=False)
        y = np.asarray(labels)
        pilot_candidate = hog_pilot_candidate()
        model = build_pipeline(pilot_candidate, X.shape[1])
        connection.send({"event": "fit_started"})
        fit_started = True
        fit_start = time.perf_counter()
        with threadpool_limits(limits=1):
            model.fit(X, y)
        fit_seconds = time.perf_counter() - fit_start
        connection.send({"event": "fit_completed", "fit_seconds": fit_seconds})
        connection.send({"event": "result", "ok": True,
                         "fit_seconds": fit_seconds,
                         "extraction_seconds": extraction_seconds,
                         "fit_started": fit_started,
                         "fit_completed": True})
    except BaseException as exc:
        try:
            connection.send({"event": "result", "ok": False,
                             "error": f"{type(exc).__name__}: {exc}",
                             "fit_started": fit_started,
                             "fit_completed": False})
        except (BrokenPipeError, EOFError, OSError):
            pass
        raise
    finally:
        connection.close()


def hog_pilot_candidate() -> Any:
    """Return the exact pilot-only classifier configuration without fitting it."""
    from src.experiments.phase42_config import Candidate
    return Candidate("HOG-PILOT", "42-E", "SGD hinge", "color_hog",
                     (("alpha", 0.0001), ("class_weight", "balanced"), ("k", "all")))


def hog_pilot_payload(train_records: list[Any]) -> list[tuple[str, str]]:
    """Serialize at most the first 500 already-aligned train records for the child."""
    return [(str(record.path), str(record.label)) for record in train_records[:PILOT_MAX_IMAGES]]


def _terminate_and_reap(process: Any, join_timeout: float = 3.0) -> None:
    """Terminate a child and escalate to kill; never return with a live worker."""
    if process.is_alive():
        process.terminate()
        process.join(timeout=join_timeout)
    if process.is_alive():
        process.kill()
        process.join(timeout=join_timeout)
    if process.is_alive():
        raise RuntimeError("HOG pilot worker could not be terminated; refusing to continue.")
    process.join(timeout=0)


def monitor_pilot_worker(
    process: Any,
    receive_connection: Any,
    deadline_seconds: float = PILOT_MAX_SECONDS,
    memory_probe: Any | None = None,
    rss_probe: Any | None = None,
    disk_probe: Any | None = None,
    storage_probe: Any | None = None,
    clock: Any = time.monotonic,
    sleeper: Any = time.sleep,
    poll_interval: float = 0.25,
) -> PilotMonitorResult:
    """Start and supervise a worker with hard wall-time, RAM, disk and cache stops.

    Probes and clock/sleeper are injectable so tests can exercise termination
    without starting extraction or fitting. The worker is always reaped.
    """
    memory_probe = memory_probe or (lambda: memory_status()[0])
    rss_probe = rss_probe or process_rss_gb
    disk_probe = disk_probe or check_disk_space
    storage_probe = storage_probe or phase42_disk_usage_mb
    started_at = clock()
    fit_started = False
    started = False
    result = None
    stop_reason = None
    result_received_elapsed = None
    fit_completed = False
    fit_seconds = None
    exit_code = None
    try:
        try:
            process.start()
            started = True
        except Exception as exc:
            try:
                try:
                    possibly_alive = process.is_alive()
                except AssertionError:
                    possibly_alive = False
                if possibly_alive:
                    _terminate_and_reap(process)
                elif getattr(process, "pid", None) is not None:
                    process.join(timeout=0)
                    if process.is_alive():
                        _terminate_and_reap(process)
                    else:
                        close = getattr(process, "close", None)
                        if close is not None:
                            close()
            except Exception as cleanup_exc:
                raise RuntimeError(
                    "Pilot worker start failed and cleanup/isolation could not be verified; aborting experiment."
                ) from cleanup_exc
            raise RuntimeError("Pilot worker could not start; aborting experiment safely.") from exc
        try:
            while True:
                elapsed = clock() - started_at
                if receive_connection.poll():
                    message = receive_connection.recv()
                    if message.get("event") == "fit_started":
                        fit_started = True
                    elif message.get("event") == "fit_completed":
                        fit_completed = True
                        fit_seconds = message.get("fit_seconds")
                    elif message.get("event") == "result":
                        result = message
                        fit_started = fit_started or bool(message.get("fit_started", False))
                        fit_completed = bool(message.get("fit_completed", False))
                        fit_seconds = message.get("fit_seconds", fit_seconds)
                        result_received_elapsed = clock() - started_at
                        process.join(timeout=0.5)
                        if result_received_elapsed > deadline_seconds:
                            stop_reason = "15-minute hard pilot deadline exceeded"
                        elif not message.get("ok"):
                            stop_reason = "pilot worker exception: " + str(message.get("error", "unspecified worker error"))
                        elif process.is_alive():
                            stop_reason = "pilot worker did not exit after reporting its result"
                        break

                if not process.is_alive():
                    process.join(timeout=0)
                    while receive_connection.poll():
                        message = receive_connection.recv()
                        if message.get("event") == "fit_started":
                            fit_started = True
                        elif message.get("event") == "fit_completed":
                            fit_completed = True
                            fit_seconds = message.get("fit_seconds")
                        elif message.get("event") == "result":
                            result = message
                            fit_started = fit_started or bool(message.get("fit_started", False))
                            fit_completed = bool(message.get("fit_completed", fit_completed))
                            fit_seconds = message.get("fit_seconds", fit_seconds)
                            result_received_elapsed = clock() - started_at
                    if result is None:
                        stop_reason = f"pilot worker exited without a result (exit code {getattr(process, 'exitcode', None)})"
                    elif result_received_elapsed is not None and result_received_elapsed > deadline_seconds:
                        stop_reason = "15-minute hard pilot deadline exceeded"
                    break

                if elapsed >= deadline_seconds:
                    stop_reason = "15-minute hard pilot deadline exceeded"
                    break
                try:
                    available_ram = float(memory_probe())
                except Exception as exc:
                    stop_reason = f"system memory monitor failed: {type(exc).__name__}: {exc}"
                    break
                try:
                    worker_rss = float(rss_probe(process.pid))
                except Exception as exc:
                    stop_reason = f"pilot process memory monitor failed: {type(exc).__name__}: {exc}"
                    break
                if available_ram < PILOT_STOP_AVAILABLE_RAM_GB:
                    stop_reason = "system available RAM fell below 1.5 GB"
                    break
                if worker_rss >= PILOT_STOP_PROCESS_RSS_GB:
                    stop_reason = "pilot process RSS reached the 1.8 GB stop threshold"
                    break
                try:
                    disk_probe()
                except Exception as exc:
                    stop_reason = f"disk-space monitor failed: {type(exc).__name__}: {exc}"
                    break
                try:
                    if float(storage_probe()) > MAX_ARTIFACT_CACHE_MB:
                        stop_reason = "Phase 4.2 cache/output budget exceeded 500 MB"
                        break
                except Exception as exc:
                    stop_reason = f"Phase 4.2 storage monitor failed: {type(exc).__name__}: {exc}"
                    break
                sleeper(min(poll_interval, max(0.0, deadline_seconds - elapsed)))
        except Exception as exc:
            stop_reason = f"pilot worker communication/supervision failed: {type(exc).__name__}: {exc}"
    finally:
        try:
            if started:
                if process.is_alive():
                    _terminate_and_reap(process)
                else:
                    process.join(timeout=0)
                exit_code = getattr(process, "exitcode", None)
                if exit_code not in (None, 0) and stop_reason is None:
                    worker_error = (result or {}).get("error")
                    detail = f"; worker error: {worker_error}" if worker_error else ""
                    stop_reason = f"pilot worker exited with nonzero code {exit_code}{detail}"
                if result is not None and not result.get("ok") and stop_reason is None:
                    stop_reason = "pilot worker exception: " + str(result.get("error", "unspecified worker error"))
                if result is not None and result.get("ok") and not fit_completed and stop_reason is None:
                    stop_reason = "pilot worker reported success without confirming fit completion"
                if process.is_alive():
                    raise RuntimeError("Pilot cleanup could not verify worker termination; aborting experiment.")
                close = getattr(process, "close", None)
                if close is not None:
                    close()
        finally:
            receive_connection.close()
    elapsed_total = result_received_elapsed if result_received_elapsed is not None else clock() - started_at
    if exit_code not in (None, 0) and stop_reason is None:
        stop_reason = f"pilot worker exited with nonzero code {exit_code}"
    return PilotMonitorResult(result, stop_reason, elapsed_total, started,
                              fit_started, fit_completed, fit_seconds, exit_code)


def _verify_safe_nonhog_continuation() -> None:
    """Recheck storage, telemetry and cache limits after pilot cleanup."""
    check_disk_space()
    available_ram, _ = memory_status()
    if available_ram < PILOT_STOP_AVAILABLE_RAM_GB:
        raise RuntimeError("Available RAM remains below 1.5 GB after pilot cleanup.")
    if phase42_disk_usage_mb() > MAX_ARTIFACT_CACHE_MB:
        raise RuntimeError("Phase 4.2 storage remains above the 500 MB safety limit.")


def _pilot_omission(reason: str, *, worker_started: bool = False,
                    fit_started: bool = False, fit_completed: bool = False,
                    elapsed_seconds: float | None = None, fit_seconds: float | None = None,
                    projected_fit_seconds: float | None = None) -> PilotOutcome:
    """Return a recoverable omission only after post-cleanup safety is confirmed."""
    try:
        _verify_safe_nonhog_continuation()
    except Exception as exc:
        raise RuntimeError(
            f"Cannot safely continue without HOG after pilot issue ({reason}); "
            f"post-cleanup safety verification failed: {type(exc).__name__}: {exc}"
        ) from exc
    return PilotOutcome("omitted", reason, worker_started, fit_started, fit_completed,
                        elapsed_seconds, fit_seconds, projected_fit_seconds)


def run_hog_pilot(train_records: list[Any], cache_size_mb: float = 0.0) -> PilotOutcome:
    """Run the bounded train-only pilot and record safe HOG omissions.

    Recoverable preflight, worker, timeout, resource-probe and fit failures
    omit HOG only after cleanup and non-HOG safety are verified. If cleanup or
    that verification fails, raise and stop the full experiment.
    """
    try:
        disks = check_disk_space()
        available, rss = memory_status()
        current_size = max(float(cache_size_mb), phase42_disk_usage_mb())
    except Exception as exc:
        return _pilot_omission(f"pilot preflight check failed: {type(exc).__name__}: {exc}")
    pilot_disk_a, pilot_disk_b = _pilot_disk_values(disks)
    okay, reason = pilot_eligibility(pilot_disk_a, pilot_disk_b, available, current_size)
    if not okay:
        return _pilot_omission(reason)
    if rss >= PILOT_STOP_PROCESS_RSS_GB:
        return _pilot_omission("process RSS already approaches 2 GB")
    if len(train_records) < PILOT_MAX_IMAGES:
        return _pilot_omission("fewer than 500 training records available")
    context = mp.get_context("spawn")
    receive_connection, send_connection = context.Pipe(duplex=False)
    records_payload = hog_pilot_payload(train_records)
    worker = context.Process(target=_hog_pilot_worker,
                             args=(records_payload, send_connection),
                             name="ecosort-phase42-hog-pilot")
    try:
        monitored = monitor_pilot_worker(worker, receive_connection)
    finally:
        send_connection.close()
    if monitored.reason:
        return _pilot_omission(
            monitored.reason, worker_started=monitored.worker_started,
            fit_started=monitored.fit_started, fit_completed=monitored.fit_completed,
            elapsed_seconds=monitored.elapsed_seconds,
            fit_seconds=monitored.fit_seconds)
    worker_result = monitored.result
    if worker_result is None or not worker_result.get("ok"):
        error = "worker returned no successful result" if worker_result is None else worker_result.get("error", "unspecified worker error")
        return _pilot_omission(
            f"unexpected pilot worker failure: {error}",
            worker_started=monitored.worker_started, fit_started=monitored.fit_started,
            fit_completed=monitored.fit_completed, elapsed_seconds=monitored.elapsed_seconds)
    try:
        final_disks = check_disk_space()
        available, _ = memory_status()
        storage_mb = phase42_disk_usage_mb()
    except Exception as exc:
        return _pilot_omission(
            f"post-pilot safety check failed: {type(exc).__name__}: {exc}",
            worker_started=monitored.worker_started, fit_started=monitored.fit_started,
            fit_completed=monitored.fit_completed, elapsed_seconds=monitored.elapsed_seconds,
            fit_seconds=worker_result.get("fit_seconds"))
    final_disk_a, final_disk_b = _pilot_disk_values(final_disks)
    passed, reason, projected = pilot_passes(
        worker_result["fit_seconds"], monitored.elapsed_seconds, available, 0.0,
        final_disk_a, final_disk_b,
    )
    if storage_mb > MAX_ARTIFACT_CACHE_MB:
        passed, reason = False, "Phase 4.2 cache/output budget exceeded 500 MB"
    outcome = PilotOutcome(
        "passed" if passed else "omitted", reason, monitored.worker_started,
        monitored.fit_started, monitored.fit_completed, monitored.elapsed_seconds,
        worker_result.get("fit_seconds"), projected)
    if not passed:
        return _pilot_omission(
            reason, worker_started=outcome.worker_started, fit_started=outcome.fit_started,
            fit_completed=outcome.fit_completed, elapsed_seconds=outcome.elapsed_seconds,
            fit_seconds=outcome.fit_seconds, projected_fit_seconds=projected)
    return outcome


def shared_nested_folds(y: np.ndarray) -> list[dict[str, Any]]:
    """Create identical deterministic inner folds for every candidate per outer fold."""
    y = np.asarray(y)
    outer = StratifiedKFold(n_splits=OUTER_FOLDS, shuffle=True, random_state=SEED)
    output = []
    for outer_id, (outer_train, outer_valid) in enumerate(outer.split(np.zeros(len(y)), y)):
        inner = StratifiedKFold(n_splits=INNER_FOLDS, shuffle=True,
                                random_state=SEED + outer_id + 1)
        inner_folds = list(inner.split(np.zeros(len(outer_train)), y[outer_train]))
        output.append({"outer_train": outer_train, "outer_valid": outer_valid,
                       "inner": inner_folds})
    return output


def _metrics(y_true: np.ndarray, y_pred: np.ndarray, labels: tuple[str, ...]) -> dict[str, Any]:
    p, r, f, support = precision_recall_fscore_support(
        y_true, y_pred, labels=labels, average=None, zero_division=0)
    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "macro_precision": float(precision_recall_fscore_support(
            y_true, y_pred, labels=labels, average="macro", zero_division=0)[0]),
        "macro_recall": float(precision_recall_fscore_support(
            y_true, y_pred, labels=labels, average="macro", zero_division=0)[1]),
        "macro_f1": float(f1_score(y_true, y_pred, labels=labels, average="macro", zero_division=0)),
        "weighted_f1": float(f1_score(y_true, y_pred, labels=labels, average="weighted", zero_division=0)),
        "per_class": {label: {"precision": float(p[i]), "recall": float(r[i]),
                              "f1": float(f[i]), "support": int(support[i])}
                      for i, label in enumerate(labels)},
    }


def _feature_blocks(records: list[Any], wanted: str) -> tuple[np.ndarray, np.ndarray]:
    rows: list[np.ndarray] = []
    labels: list[str] = []
    for record in records:
        vector, _ = extract_record_features(record, wanted)
        rows.append(vector)
        labels.append(record.label)
    return np.vstack(rows).astype(np.float32, copy=False), np.asarray(labels)


def _evaluate_inner(candidate: Any, X: np.ndarray, y: np.ndarray,
                    outer_train: np.ndarray, inner_folds: list[tuple[np.ndarray, np.ndarray]],
                    completed_folds: dict[int, dict[str, float]] | None = None,
                    on_fold_completed: Any | None = None) -> dict[str, list[float]]:
    scores: list[float] = []
    fit_seconds: list[float] = []
    prediction_seconds: list[float] = []
    completed_folds = completed_folds or {}
    for fold_index, (inner_train, inner_valid) in enumerate(inner_folds):
        if fold_index in completed_folds:
            saved = completed_folds[fold_index]
            scores.append(float(saved["macro_f1"]))
            fit_seconds.append(float(saved["fit_seconds"]))
            prediction_seconds.append(float(saved["prediction_seconds"]))
            continue
        model = build_pipeline(candidate, X.shape[1])
        fit_rows = outer_train[inner_train]
        valid_rows = outer_train[inner_valid]
        start = time.perf_counter()
        with threadpool_limits(limits=1):
            model.fit(X[fit_rows], y[fit_rows])
        fit_seconds.append(time.perf_counter() - start)
        start = time.perf_counter()
        with threadpool_limits(limits=1):
            pred = model.predict(X[valid_rows])
        prediction_seconds.append(time.perf_counter() - start)
        fold_result = {
            "macro_f1": float(f1_score(y[valid_rows], pred, average="macro", zero_division=0)),
            "fit_seconds": fit_seconds[-1],
            "prediction_seconds": prediction_seconds[-1],
        }
        scores.append(fold_result["macro_f1"])
        if on_fold_completed is not None:
            on_fold_completed(fold_index, fold_result)
        del model, pred
    return {"macro_f1": scores, "fit_seconds": fit_seconds,
            "prediction_seconds": prediction_seconds}


def _timing_summary(records: list[dict[str, Any]], fit_field: str,
                    prediction_field: str) -> dict[str, Any]:
    fit_values = [float(record[fit_field]) for record in records]
    prediction_values = [float(record[prediction_field]) for record in records]
    summarize = lambda values: {"mean_seconds": float(np.mean(values)),
                                "std_seconds": float(np.std(values, ddof=1)) if len(values) > 1 else 0.0,
                                "observations": len(values)}
    return {"fit": summarize(fit_values), "prediction": summarize(prediction_values)}


def build_phase42_report(metadata: dict[str, Any]) -> str:
    """Render measured Phase 4.2 outputs; accepts synthetic metadata in safe tests."""
    accounting = metadata["fit_accounting"]
    outer_summary = metadata["global_selection_outer_mean_std"]
    pooled = metadata["global_selection_pooled_oof_metrics"]
    provenance = metadata.get("data_provenance", {})
    lines = [
        "# Phase 4.2 — rapport des expériences", "",
        "## Provenance des données", "",
        ("Statut: " + str(provenance.get("status", "indisponible")) + "; source commit: " +
         str(provenance.get("source_revision", "indisponible")) + "; empreinte du paquet train-only: " +
         str(provenance.get("training_package_sha256", "indisponible")) + "."),
        str(provenance.get("note", "Aucune note de provenance fournie.")),
        "L’identité historique exacte des lignes image Phase 2 n’est pas revendiquée.", "",
        "## Protocole et sélection", "", metadata["selection_procedure"], "",
        (f"Candidats: {metadata['candidate_count']}; fits CV: "
         f"{accounting['nested_cv_fits']} ({accounting['inner_cv_fits']} internes + "
         f"{accounting['outer_refits']} réajustements externes); fit pilote séparé: "
         f"{accounting['pilot_fit_attempts']}; total des appels fit: "
         f"{accounting['total_fit_attempts_including_pilot']}.") , "",
        ("Pilote HOG: " + metadata.get("pilot_status", "indisponible") + " — " +
         metadata.get("pilot_reason", metadata.get("hog_decision", "indisponible")) +
         f"; worker démarré={metadata.get('pilot_worker_started', 'indisponible')}, "
         f"fit démarré={metadata.get('pilot_fit_started', 'indisponible')}, "
         f"fit terminé={metadata.get('pilot_fit_completed', 'indisponible')}."), "",
        "## Environnement d'exécution", "",
    ]
    environment = metadata.get("environment", {})
    os_info = environment.get("os", {})
    packages = environment.get("packages", {})
    cpu = environment.get("cpu", {})
    lines.extend([
        (f"Protocole {environment.get('protocol_version', 'indisponible')}; "
         f"graine {environment.get('random_seed', 'indisponible')}; "
         f"OS {os_info.get('system') or 'indisponible'} {os_info.get('release') or ''} "
         f"{os_info.get('version') or ''}; Python {environment.get('python_version') or 'indisponible'}."),
        ("Paquets: NumPy " + str(packages.get("numpy") or "indisponible") +
         ", scikit-learn " + str(packages.get("scikit_learn") or "indisponible") +
         ", SciPy " + str(packages.get("scipy") or "indisponible") +
         ", Pillow " + str(packages.get("pillow") or "indisponible") + "."),
        ("CPU: " + str(cpu.get("processor") or "indisponible") +
         f" ({cpu.get('logical_cpu_count') or 'indisponible'} logiques); "
         f"RAM installée: {environment.get('installed_ram_gib') or 'indisponible'} GiB."),
        "Limites configurées des bibliothèques numériques: " + json.dumps(
            environment.get("configured_numerical_library_thread_limits", {}),
            ensure_ascii=False, sort_keys=True) + ".",
        ("État du pilote: " + str(environment.get("pilot_status", "indisponible")) +
         " — " + str(environment.get("pilot_reason", "indisponible")) + "."), "",
        "## Moyenne et écart-type des plis externes", "",
        "Ces scores évaluent la procédure de sélection propre à chaque pli externe.", "",
        "| Mesure | Moyenne | Écart-type |",
        "|---|---:|---:|",
    ])
    for name, values in outer_summary.items():
        lines.append(f"| {name} | {values['mean']:.4f} | {values['std']:.4f} |")
    lines.extend(["", "## Métriques OOF regroupées", "",
                  "Ces métriques sont calculées sur les prédictions hors pli des 3 801 lignes train; "
                  "elles ne sont pas la moyenne des trois scores externes.", "",
                  "| Mesure | Score |", "|---|---:|"])
    for name in ("accuracy", "macro_precision", "macro_recall", "macro_f1", "weighted_f1"):
        lines.append(f"| {name} | {pooled[name]:.4f} |")
    lines.extend(["", "### Résultats OOF par classe", "",
                  "| Classe | Précision | Rappel | F1 | Support |",
                  "|---|---:|---:|---:|---:|"])
    for label, values in pooled["per_class"].items():
        lines.append(f"| {label} | {values['precision']:.4f} | {values['recall']:.4f} | "
                     f"{values['f1']:.4f} | {values['support']} |")
    outer_timing = metadata["outer_selected_timing_summary"]
    lines.extend(["", "## Temps des réajustements externes sélectionnés", "",
                  "Temps des trois gagnants globaux par pli externe, réutilisés parmi les fits par groupe.", "",
                  "| Étape | Moyenne (s) | Écart-type (s) | Nombre de plis |",
                  "|---|---:|---:|---:|"])
    for step, values in outer_timing.items():
        lines.append(f"| {step} | {values['mean_seconds']:.4f} | {values['std_seconds']:.4f} | {values['observations']} |")
    group_timing = metadata["outer_group_timing_summary"]
    lines.extend(["", "Temps des cinq fits de finalistes par pli externe (résultats descriptifs par groupe):", "",
                  "| Étape | Moyenne (s) | Écart-type (s) | Fits |",
                  "|---|---:|---:|---:|"])
    for step, values in group_timing.items():
        lines.append(f"| {step} | {values['mean_seconds']:.4f} | {values['std_seconds']:.4f} | {values['observations']} |")
    lines.extend(["", "## Temps CV interne des candidats", "",
                  "Ces temps servent à décrire le coût de sélection; ils ne sont pas les temps d'évaluation externe.", "",
                  "| Candidat | Fit moyen (s) | Fit écart-type (s) | Prédiction moyenne (s) | Plis |",
                  "|---|---:|---:|---:|---:|"])
    for candidate_id, values in metadata["inner_candidate_timing_summary"].items():
        lines.append(f"| {candidate_id} | {values['fit']['mean_seconds']:.4f} | "
                     f"{values['fit']['std_seconds']:.4f} | "
                     f"{values['prediction']['mean_seconds']:.4f} | {values['fit']['observations']} |")
    lines.extend(["", "## Limites et interprétation", "", *metadata["limitations"], "",
                  "Le jeu de test n'a pas été lu ni évalué."])
    return "\n".join(lines) + "\n"


def _initialize_run_dirs(resume: bool) -> None:
    """Create isolated run destinations, refusing accidental reuse or overwrite."""
    if RESULTS_DIR.exists() or REPORTS_DIR.exists():
        if not resume:
            raise FileExistsError("Run output directories exist; use a new run ID or explicit resume.")
        if (RESULTS_DIR.parent / "COMPLETE.json").exists():
            raise FileExistsError("This run is already complete; completed outputs are immutable.")
        if not (RESULTS_DIR / "checkpoints").is_dir():
            raise FileNotFoundError("Resume requires this run's checkpoint directory.")
    else:
        if resume:
            raise FileNotFoundError("Resume requested but this run has no output directory.")
        RESULTS_DIR.mkdir(parents=True, exist_ok=False)
        REPORTS_DIR.mkdir(parents=True, exist_ok=False)


def _write_json_new(path: Path, value: Any) -> None:
    """Write one immutable output file; never replace an existing artifact."""
    payload = json.dumps(value, ensure_ascii=False, indent=2).encode("utf-8") + b"\n"
    with path.open("xb") as stream:
        stream.write(payload)
        stream.flush()
        os.fsync(stream.fileno())


def _sha256_path(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def output_path(base: Path, filename: str) -> Path:
    """Resolve an output and reject paths escaping either Phase 4.2 directory."""
    base = Path(base).resolve()
    if base not in {RESULTS_DIR.resolve(), REPORTS_DIR.resolve()}:
        raise ValueError("Phase 4.2 writes are restricted to results/phase4_2 or reports/phase4_2.")
    target = (base / filename).resolve()
    if not target.is_relative_to(base):
        raise ValueError("Output path escapes its Phase 4.2 destination.")
    return target


def _pilot_from_checkpoint(value: dict[str, Any]) -> PilotOutcome:
    return PilotOutcome(**value)


def _run_signature(package: Any) -> dict[str, Any]:
    registry = [{"id": item.candidate_id, "group": item.group, "model": item.model,
                 "feature_set": item.feature_set, "parameters": item.parameters()}
                for item in eligible_candidates(True)]
    environment = collect_environment_metadata("signature", "")
    return {
        "protocol_version": PHASE42_PROTOCOL_VERSION,
        "seed": SEED,
        "candidate_registry_sha256": stable_digest(registry),
        "train_package_sha256": package.package_sha256,
        "train_idx_sha256": package.manifest["train_idx_sha256"],
        "runtime": {"os": environment["os"], "python_version": environment["python_version"],
                    "packages": environment["packages"], "cpu": environment["cpu"],
                    "configured_threads": environment["configured_numerical_library_thread_limits"]},
    }


def run_experiment(
    train_package_path: Path,
    checksum_path: Path,
    extraction_dir: Path,
    run_dir: Path,
    resume: bool = False,
) -> dict[str, Any]:
    """Run only from the approved train-only package after explicit CLI opt-in."""
    global RESULTS_DIR, REPORTS_DIR
    run_dir = Path(run_dir).resolve()
    RESULTS_DIR = run_dir / "results"
    REPORTS_DIR = run_dir / "reports"
    check_disk_space()
    configure_d_storage()
    _initialize_run_dirs(resume)
    training_package = extract_and_validate_train_only_package(
        train_package_path, checksum_path, extraction_dir)
    train_idx = training_package.train_indices
    train_records = list(training_package.records)
    signature = _run_signature(training_package)
    checkpoint = CheckpointStore(RESULTS_DIR / "checkpoints", signature, resume=resume)

    if "run_initialized" not in checkpoint.state["completed"]:
        checkpoint.commit("run_initialized", {"train_rows": len(train_records), "seed": SEED})

    pilot_value = checkpoint.state["completed"].get("pilot_result")
    if pilot_value is None:
        if "pilot_attempt_open" in checkpoint.state["completed"]:
            raise RuntimeError(
                "The previous HOG pilot was interrupted before its outcome was checkpointed; "
                "start a new run ID so pilot fit accounting remains truthful."
            )
        checkpoint.commit("pilot_attempt_open", {"state": "started; outcome pending"})
        pilot = run_hog_pilot(train_records)
        pilot_value = {
            "status": pilot.status, "reason": pilot.reason,
            "worker_started": pilot.worker_started, "fit_started": pilot.fit_started,
            "fit_completed": pilot.fit_completed, "elapsed_seconds": pilot.elapsed_seconds,
            "fit_seconds": pilot.fit_seconds, "projected_fit_seconds": pilot.projected_fit_seconds,
        }
        checkpoint.commit("pilot_result", pilot_value)
    pilot = _pilot_from_checkpoint(pilot_value)
    hog_ok = pilot.status == "passed"
    hog_reason = pilot.reason
    projected_seconds = pilot.projected_fit_seconds
    candidates = eligible_candidates(hog_ok)
    budget = candidate_budget(include_hog=hog_ok)
    if budget["total_fits"] != (501 if hog_ok else 417):
        raise RuntimeError("Internal Phase 4.2 fit accounting failed.")
    accounting = fit_accounting(hog_ok, pilot.worker_started,
                                pilot.fit_started, pilot.fit_completed)
    # Same outer and inner split objects are reused for every model on each family.
    fold_plan = shared_nested_folds(np.asarray([r.label for r in train_records]))
    labels = tuple(CLASS_NAMES)
    inner_records: list[dict[str, Any]] = []
    outer_records: list[dict[str, Any]] = []
    oof_rows: list[dict[str, Any]] = []
    global_oof_rows: list[dict[str, Any]] = []
    global_outer_winners: dict[int, str] = {}
    group_winners: dict[tuple[int, str], Any] = {}
    inner_score_map: dict[tuple[int, str], dict[str, list[float]]] = {}

    # One feature family is held at a time. References can use a different
    # family within the same group, so candidate evaluation is grouped by family.
    for family in dict.fromkeys(item.feature_set for item in candidates):
        family_candidates = [item for item in candidates if item.feature_set == family]
        X, y = _feature_blocks(train_records, family)
        for outer_number, fold in enumerate(fold_plan):
            score_map = inner_score_map.setdefault((outer_number, family), {})
            for candidate in family_candidates:
                completed_folds: dict[int, dict[str, float]] = {}
                for fold_index in range(len(fold["inner"])):
                    event_key = f"inner:{outer_number + 1}:{candidate.candidate_id}:fold:{fold_index + 1}"
                    saved = checkpoint.state["completed"].get(event_key)
                    if saved is not None:
                        completed_folds[fold_index] = saved["result"]

                def save_inner_fold(fold_index: int, result: dict[str, float],
                                    *, outer_id: int = outer_number + 1,
                                    candidate_id: str = candidate.candidate_id) -> None:
                    event_key = f"inner:{outer_id}:{candidate_id}:fold:{fold_index + 1}"
                    checkpoint.commit(event_key, {"result": result})

                evaluation = _evaluate_inner(
                    candidate, X, y, fold["outer_train"], fold["inner"],
                    completed_folds, save_inner_fold,
                )
                scores = evaluation["macro_f1"]
                record = {"outer_fold": outer_number + 1, "candidate_id": candidate.candidate_id,
                          "group": candidate.group, "feature_set": family,
                          "inner_macro_f1": scores, "mean_macro_f1": float(np.mean(scores)),
                          "fit_seconds": evaluation["fit_seconds"],
                          "prediction_seconds": evaluation["prediction_seconds"]}
                score_map[candidate.candidate_id] = scores
                inner_records.append(record)
                check_disk_space()
        del X, y
        gc.collect()

    # First choose one group finalist per group inside each outer fold, using
    # only that fold's three shared inner scores.
    for outer_number, fold in enumerate(fold_plan):
        for group in ("42-A", "42-B", "42-C", "42-D", "42-E"):
            group_candidates = tuple(item for item in candidates if item.group == group)
            if not group_candidates:
                continue
            accumulated: dict[str, list[float]] = {}
            for item in group_candidates:
                fam_scores = inner_score_map.get((outer_number, item.feature_set), {}).get(item.candidate_id)
                if fam_scores:
                    accumulated[item.candidate_id] = fam_scores
            winner = select_within_one_se(accumulated, group_candidates)
            group_winners[(outer_number, group)] = winner

    # The global procedure compares the five group finalists directly on the
    # same three inner validation folds, before any outer score is calculated.
    # The winning already-refitted group model is reused; no extra fit is needed.
    global_outer_winners: dict[int, str] = {}
    for outer_number in range(OUTER_FOLDS):
        finalists = [group_winners[(outer_number, group)] for group in
                     ("42-A", "42-B", "42-C", "42-D", "42-E")
                     if (outer_number, group) in group_winners]
        finalist_scores = {candidate.candidate_id:
                           inner_score_map[(outer_number, candidate.feature_set)][candidate.candidate_id]
                           for candidate in finalists}
        global_winner = select_outer_fold_winner(tuple(finalists), finalist_scores)
        global_outer_winners[outer_number + 1] = global_winner.candidate_id

    # Refit all group finalists for descriptive group results. The global
    # selection procedure reuses its corresponding outer-training fit.
    for outer_number, fold in enumerate(fold_plan):
        for group in ("42-A", "42-B", "42-C", "42-D", "42-E"):
            winner = group_winners.get((outer_number, group))
            if winner is None:
                continue
            event_key = f"outer:{outer_number + 1}:{group}"
            saved = checkpoint.state["completed"].get(event_key)
            if saved is not None:
                outer_records.append(saved["record"])
                oof_rows.extend(saved["oof_rows"])
                continue
            X, y = _feature_blocks(train_records, winner.feature_set)
            model = build_pipeline(winner, X.shape[1])
            start = time.perf_counter()
            with threadpool_limits(limits=1):
                model.fit(X[fold["outer_train"]], y[fold["outer_train"]])
            fit_time = time.perf_counter() - start
            start = time.perf_counter()
            with threadpool_limits(limits=1):
                pred = model.predict(X[fold["outer_valid"]])
            prediction_time = time.perf_counter() - start
            fold_metrics = _metrics(y[fold["outer_valid"]], pred, labels)
            record = {"outer_fold": outer_number + 1, "group": group,
                      "candidate_id": winner.candidate_id,
                      "feature_set": winner.feature_set,
                      "global_selection_procedure":
                          winner.candidate_id == global_outer_winners[outer_number + 1],
                      "fit_time_seconds": fit_time,
                      "prediction_time_seconds": prediction_time,
                      "metrics": fold_metrics}
            event_oof = []
            for row, predicted in zip(fold["outer_valid"], pred, strict=True):
                event_oof.append({"outer_fold": outer_number + 1, "group": group,
                                  "train_position": int(row), "original_index": int(train_idx[row]),
                                  "y_true": str(y[row]), "y_pred": str(predicted),
                                  "candidate_id": winner.candidate_id})
            checkpoint.commit(event_key, {"record": record, "oof_rows": event_oof})
            outer_records.append(record)
            oof_rows.extend(event_oof)
            del model, X, y, pred
            gc.collect()
    for fold_no, winner_id in global_outer_winners.items():
        global_oof_rows.extend(row for row in oof_rows
                               if row["outer_fold"] == fold_no and row["candidate_id"] == winner_id)
    global_oof_rows.sort(key=lambda row: row["original_index"])
    if len(global_oof_rows) != len(train_idx) or len({row["original_index"] for row in global_oof_rows}) != len(train_idx):
        raise RuntimeError("Global nested-CV OOF predictions do not cover each training row exactly once.")
    oof_metrics = _metrics(np.asarray([row["y_true"] for row in global_oof_rows]),
                           np.asarray([row["y_pred"] for row in global_oof_rows]), labels)
    outer_global_metrics = []
    for fold_no in range(1, OUTER_FOLDS + 1):
        fold_rows = [row for row in global_oof_rows if row["outer_fold"] == fold_no]
        outer_global_metrics.append({"outer_fold": fold_no, "metrics": _metrics(
            np.asarray([row["y_true"] for row in fold_rows]),
            np.asarray([row["y_pred"] for row in fold_rows]), labels)})
    outer_summary = {}
    for metric in ("accuracy", "macro_precision", "macro_recall", "macro_f1", "weighted_f1"):
        values = [row["metrics"][metric] for row in outer_global_metrics]
        outer_summary[metric] = {"mean": float(np.mean(values)),
                                 "std": float(np.std(values, ddof=1))}

    generation = f"generation-{uuid.uuid4().hex}"
    result_generation = RESULTS_DIR / generation
    report_generation = REPORTS_DIR / generation
    result_generation.mkdir(parents=False, exist_ok=False)
    report_generation.mkdir(parents=False, exist_ok=False)
    pd.DataFrame(inner_records).to_csv(output_path(RESULTS_DIR, f"{generation}/inner_candidate_scores.csv"), index=False)
    pd.DataFrame(outer_records).to_json(output_path(RESULTS_DIR, f"{generation}/outer_fold_metrics.json"), orient="records", indent=2)
    pd.DataFrame(oof_rows).to_csv(output_path(RESULTS_DIR, f"{generation}/group_outer_oof_predictions.csv"), index=False)
    pd.DataFrame(global_oof_rows).to_csv(output_path(RESULTS_DIR, f"{generation}/global_selection_oof_predictions.csv"), index=False)
    selected_outer_records = [item for item in outer_records if item["global_selection_procedure"]]
    outer_selected_timing = _timing_summary(selected_outer_records,
                                            "fit_time_seconds", "prediction_time_seconds")
    outer_group_timing = _timing_summary(outer_records,
                                         "fit_time_seconds", "prediction_time_seconds")
    inner_candidate_timing = {}
    for candidate in candidates:
        rows = [row for row in inner_records if row["candidate_id"] == candidate.candidate_id]
        flattened = [{"fit": fit_time, "prediction": prediction_time}
                     for row in rows for fit_time, prediction_time in
                     zip(row["fit_seconds"], row["prediction_seconds"], strict=True)]
        inner_candidate_timing[candidate.candidate_id] = _timing_summary(
            flattened, "fit", "prediction")
    environment = collect_environment_metadata(pilot.status, pilot.reason)
    metadata = {"protocol": "nested stratified 3x3 CV on Phase 3 train partition only",
                "protocol_version": PHASE42_PROTOCOL_VERSION,
                "seed": SEED, "train_observations": len(train_idx), "hog_included": hog_ok,
                "hog_decision": hog_reason, "hog_projected_fit_seconds": projected_seconds,
                "pilot_status": pilot.status, "pilot_reason": pilot.reason,
                "pilot_worker_started": pilot.worker_started,
                "pilot_fit_started": pilot.fit_started,
                "pilot_fit_completed": pilot.fit_completed,
                "pilot_elapsed_seconds": pilot.elapsed_seconds,
                "pilot_fit_seconds": pilot.fit_seconds,
                "environment": environment,
                "candidate_count": budget["candidates"], "fit_budget": budget,
                "fit_accounting": accounting,
                "global_selection_outer_fold_candidates": global_outer_winners,
                "global_selection_outer_fold_metrics": outer_global_metrics,
                "global_selection_outer_mean_std": outer_summary,
                "global_selection_pooled_oof_metrics": oof_metrics,
                "outer_selected_timing_summary": outer_selected_timing,
                "outer_group_timing_summary": outer_group_timing,
                "inner_candidate_timing_summary": inner_candidate_timing,
                "selection_procedure": (
                    "For each outer fold, each of the five groups selects one finalist using only its "
                    "three shared inner-fold Macro-F1 scores and the one-SE rule. The global procedure "
                    "then compares those five finalists on those same three folds using one-SE and the "
                    "predeclared simplicity tie-break. It selects before outer predictions are scored. "
                    "Outer-fold scores are evaluation only; group-specific outer results are descriptive."),
                "limitations": [
                    "The one-SE threshold is a heuristic based on only three inner folds, not a formal confidence interval.",
                    "The global procedure selects among the five per-group finalists; it is not a single final model selection across folds.",
                    "Outer timing covers the selected/refitted outer winners; inner timing describes candidate selection and excludes image feature extraction.",
                    "Pooled OOF metrics summarize fold-specific selected candidates and must not be interpreted as one fixed pipeline's score.",
                ],
                "outer_metrics_are_selection_procedure_estimate": True,
                "data_provenance": {
                    "status": "reconstructed_not_historically_verified",
                    "source_revision": training_package.manifest["source"]["revision"],
                    "source_remote": training_package.manifest["source"]["remote"],
                    "train_idx_sha256": training_package.manifest["train_idx_sha256"],
                    "training_package_sha256": training_package.package_sha256,
                    "note": training_package.manifest["provenance_note"],
                },
                "test_partition_accessed": False}
    _write_json_new(output_path(RESULTS_DIR, f"{generation}/phase42_metadata.json"), metadata)
    report = build_phase42_report(metadata)
    with output_path(REPORTS_DIR, f"{generation}/phase42_report.md").open("x", encoding="utf-8", newline="\n") as stream:
        stream.write(report)
    files = [result_generation / name for name in (
        "inner_candidate_scores.csv", "outer_fold_metrics.json",
        "group_outer_oof_predictions.csv", "global_selection_oof_predictions.csv",
        "phase42_metadata.json")]
    files.append(report_generation / "phase42_report.md")
    completion = {"schema_version": "phase42-completion-v1",
                  "generation": generation,
                  "files": {path.relative_to(run_dir).as_posix(): _sha256_path(path) for path in files}}
    _write_json_new(run_dir / "COMPLETE.json", completion)
    return metadata


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--execute-phase42", action="store_true",
                        help="Explicitly execute the expensive approved experiment.")
    parser.add_argument("--check-only", action="store_true",
                        help="Check dependencies and current resources without opening data or running models.")
    parser.add_argument("--train-package", type=Path,
                        help="Validated reconstructed train-only ZIP; historical NPZ inputs are not accepted.")
    parser.add_argument("--package-sha256", type=Path,
                        help="SHA-256 sidecar for the training-only ZIP.")
    parser.add_argument("--extraction-dir", type=Path,
                        help="New runtime-local directory for validated training images.")
    parser.add_argument("--run-dir", type=Path,
                        help="New isolated Phase 4.2 run directory, or an existing run with --resume.")
    parser.add_argument("--resume", action="store_true",
                        help="Resume only from a matching, checksummed checkpoint.")
    parser.add_argument("--runtime-dir", type=Path,
                        help="Runtime-local scratch directory for temporary files and extracted training images.")
    args = parser.parse_args()
    if args.check_only:
        if args.execute_phase42:
            parser.error("--check-only and --execute-phase42 cannot be combined.")
        lock = ROOT / "requirements-phase42-colab.lock"
        python_lock = ROOT / "colab" / "phase4_2" / "python-version.txt"
        versions = validate_runtime(lock, python_lock)
        disk = check_disk_space()
        ram = memory_status()
        print(json.dumps({"runtime": versions, "disk": disk,
                          "available_ram_gib": ram[0], "process_rss_gib": ram[1]}, indent=2))
        return
    if not args.execute_phase42:
        parser.error("No experiment was run. Use --execute-phase42 only after implementation review and approval.")
    if not all((args.train_package, args.package_sha256, args.extraction_dir, args.run_dir)):
        parser.error("Execution requires --train-package, --package-sha256, --extraction-dir and --run-dir.")
    validate_runtime(ROOT / "requirements-phase42-colab.lock",
                     ROOT / "colab" / "phase4_2" / "python-version.txt")
    if args.runtime_dir is not None:
        os.environ["ECOSORT_PHASE42_RUNTIME_DIR"] = str(args.runtime_dir.resolve())
    run_experiment(args.train_package, args.package_sha256,
                   args.extraction_dir, args.run_dir, args.resume)


if __name__ == "__main__":
    main()
