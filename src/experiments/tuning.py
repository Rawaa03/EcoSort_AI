"""Sequential, resumable Phase 4 search; consumes original training rows only."""

from __future__ import annotations

import argparse
import gc
import hashlib
import json
import os
import shutil
import sys
import tempfile
import time
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
import sklearn
from sklearn.base import clone
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score
from sklearn.model_selection import StratifiedKFold, train_test_split
from threadpoolctl import threadpool_limits

from src.experiments.data import FEATURE_KEYS
from src.experiments.tuning_config import (
    CV_FOLDS, SEED, SELECTION_FRACTION, SELECTION_SEED, SearchGroup, candidate_budget,
    sampled_candidates, search_groups,
)
from src.models.classifiers import build_baseline

ROOT = Path(__file__).resolve().parents[2]
FEATURES_PATH = ROOT / "data" / "processed" / "feature_matrices.npz"
SPLIT_PATH = ROOT / "results" / "phase3" / "split_indices.npz"
PHASE3_RESULTS = ROOT / "results" / "phase3" / "baseline_results.csv"
RESULTS_DIR = ROOT / "results" / "phase4"
REPORTS_DIR = ROOT / "reports" / "phase4"
CHECKPOINT_PATH = RESULTS_DIR / "tuning_checkpoint.csv"
DEFAULT_REFERENCE_PATH = RESULTS_DIR / "default_references.csv"
SELECTION_PATH = RESULTS_DIR / "internal_selection_results.csv"
OMITTED_CANDIDATES = {
    ("random_forest__combined", "random_004"):
        "max_features=0.5, n_estimators=150, max_depth=40, class_weight='balanced', min_samples_leaf=2; "
        "premier pli non terminé après plusieurs minutes, tandis que la référence RF × Combined prenait environ 16 s/pli.",
}
def configure_d_storage() -> dict[str, str]:
    """Set Python, joblib, plotting, and package caches to the Phase 4 area on D:."""
    dirs = {
        "TEMP": RESULTS_DIR / "tmp",
        "TMP": RESULTS_DIR / "tmp",
        "TMPDIR": RESULTS_DIR / "tmp",
        "JOBLIB_TEMP_FOLDER": RESULTS_DIR / "joblib_tmp",
        "PYTHONPYCACHEPREFIX": RESULTS_DIR / "pycache",
        "MPLCONFIGDIR": RESULTS_DIR / "mplconfig",
        "XDG_CACHE_HOME": RESULTS_DIR / "cache",
        "PIP_CACHE_DIR": RESULTS_DIR / "pip_cache",
    }
    for name, path in dirs.items():
        path.mkdir(parents=True, exist_ok=True)
        os.environ[name] = str(path)
    for name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
        os.environ[name] = "1"
    tempfile.tempdir = None
    actual_temp = Path(tempfile.gettempdir()).resolve()
    if not actual_temp.is_relative_to(RESULTS_DIR.resolve()):
        raise RuntimeError(f"Python temp directory is not under D: Phase 4 storage: {actual_temp}")
    if sys.pycache_prefix is None or not Path(sys.pycache_prefix).resolve().is_relative_to(RESULTS_DIR.resolve()):
        raise RuntimeError("Python bytecode cache was not redirected to D: before the interpreter started; use scripts/run_phase4.ps1.")
    return {name: str(path) for name, path in dirs.items()}


def check_disk_space() -> dict[str, float]:
    """Fail closed before creating artifacts or running any estimator."""
    c_free = shutil.disk_usage(Path("C:/")).free / (1024 ** 3)
    d_free = shutil.disk_usage(Path("D:/")).free / (1024 ** 3)
    if c_free < 2.0:
        raise RuntimeError(f"Phase 4 stopped: C: has only {c_free:.3f} GB free; at least 2 GB is required.")
    if d_free < 5.0:
        raise RuntimeError(f"Phase 4 stopped: D: has only {d_free:.3f} GB free; at least 5 GB is required.")
    return {"C_free_gb": round(c_free, 3), "D_free_gb": round(d_free, 3)}


def load_saved_train_indices() -> np.ndarray:
    """Read only train_idx from the Phase 3 split; never access test_idx here."""
    with np.load(SPLIT_PATH, allow_pickle=False) as split_archive:
        train_idx = np.asarray(split_archive["train_idx"], dtype=np.int64)
    if train_idx.ndim != 1 or not len(train_idx) or len(np.unique(train_idx)) != len(train_idx):
        raise ValueError("Saved training indices are empty or duplicated.")
    return train_idx


def load_one_training_feature(feature_set: str, train_idx: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Read one matrix family and return only rows indexed by the saved train split."""
    if feature_set not in FEATURE_KEYS:
        raise ValueError(f"Unknown feature family: {feature_set}")
    with np.load(FEATURES_PATH, allow_pickle=False) as archive:
        if "y" not in archive.files or FEATURE_KEYS[feature_set] not in archive.files:
            raise ValueError(f"Missing training labels or feature array for {feature_set}.")
        full_labels = archive["y"]
        if train_idx.max(initial=-1) >= len(full_labels):
            raise ValueError("Training split contains indices outside the feature dataset.")
        y_train = np.asarray(full_labels[train_idx]).copy()
        full_matrix = archive[FEATURE_KEYS[feature_set]]
        if full_matrix.ndim != 2 or full_matrix.shape[0] != len(full_labels):
            raise ValueError(f"Invalid matrix shape for {feature_set}: {full_matrix.shape}.")
        X_train = np.asarray(full_matrix[train_idx], dtype=np.float32).copy()
    del full_labels, full_matrix
    if len(y_train) != len(X_train) or not np.isfinite(X_train).all():
        raise ValueError(f"Training matrix/labels for {feature_set} are misaligned or non-finite.")
    return X_train, y_train


def split_training_partition(
    X_train: np.ndarray, y_train: np.ndarray, train_idx: np.ndarray
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Make a stratified dev/selection split from Phase 3 train rows only."""
    local = np.arange(len(y_train))
    dev_pos, selection_pos = train_test_split(
        local, test_size=SELECTION_FRACTION, random_state=SELECTION_SEED, stratify=y_train
    )
    if np.intersect1d(dev_pos, selection_pos).size:
        raise RuntimeError("Internal development and selection rows overlap.")
    return (X_train[dev_pos], y_train[dev_pos], X_train[selection_pos], y_train[selection_pos],
            train_idx[dev_pos], train_idx[selection_pos])


def make_shared_folds(y_dev: np.ndarray) -> list[tuple[np.ndarray, np.ndarray]]:
    splitter = StratifiedKFold(n_splits=CV_FOLDS, shuffle=True, random_state=SEED)
    return list(splitter.split(np.zeros(len(y_dev)), y_dev))


def _canonical_params(params: dict[str, Any]) -> str:
    return json.dumps(params, sort_keys=True, separators=(",", ":"), default=str)


def _append_checkpoint(path: Path, rows: list[dict[str, Any]], row: dict[str, Any]) -> None:
    """Atomically rewrite one small CSV checkpoint on D: after each candidate."""
    rows.append(row)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp_dir = path.parent / "tmp"
    temp_dir.mkdir(parents=True, exist_ok=True)
    temp_path = temp_dir / f"{path.stem}.{os.getpid()}.tmp"
    pd.DataFrame(rows).to_csv(temp_path, index=False)
    temp_path.replace(path)


def _evaluate_candidate(
    model: str, X_dev: np.ndarray, y_dev: np.ndarray,
    folds: list[tuple[np.ndarray, np.ndarray]], params: dict[str, Any],
) -> dict[str, Any]:
    estimator = build_baseline(model, seed=SEED)
    if model == "KNN":
        estimator.set_params(classifier__n_jobs=1)
    if params:
        estimator.set_params(**params)
    fold_scores: list[dict[str, float]] = []
    fit_times: list[float] = []
    evaluation_times: list[float] = []
    for fold_number, (train_fold, validation_fold) in enumerate(folds, start=1):
        disk = check_disk_space()
        fold_model = clone(estimator)
        start = time.perf_counter()
        with threadpool_limits(limits=1):
            fold_model.fit(X_dev[train_fold], y_dev[train_fold])
        fit_times.append(time.perf_counter() - start)
        start = time.perf_counter()
        with threadpool_limits(limits=1):
            predictions = fold_model.predict(X_dev[validation_fold])
            fold_scores.append(_metrics(y_dev[validation_fold], predictions))
        evaluation_times.append(time.perf_counter() - start)
        del fold_model, predictions
        if fold_number < len(folds):
            after_fold = check_disk_space()
            print(f"  pli {fold_number}/{len(folds)} terminé; C: {after_fold['C_free_gb']:.3f} GB, "
                  f"D: {after_fold['D_free_gb']:.3f} GB", flush=True)
    check_disk_space()
    output: dict[str, Any] = {}
    for metric in fold_scores[0]:
        values = [fold[metric] for fold in fold_scores]
        output[f"{metric}_mean"] = float(np.mean(values))
        output[f"{metric}_std"] = float(np.std(values, ddof=1))
    output["fit_time_mean_s"] = float(np.mean(fit_times))
    output["evaluation_time_mean_s"] = float(np.mean(evaluation_times))
    return output


def _candidate_rows(group: SearchGroup) -> list[tuple[str, str, dict[str, Any]]]:
    return [("baseline", "Phase 3 default", {}), *[
        (f"random_{index:03d}", "random_search", params)
        for index, params in enumerate(sampled_candidates(group), start=1)
    ]]


def _run_group(
    group: SearchGroup,
    X_dev: np.ndarray,
    y_dev: np.ndarray,
    folds: list[tuple[np.ndarray, np.ndarray]],
    checkpoint_rows: list[dict[str, Any]],
    checkpoint_path: Path = CHECKPOINT_PATH,
    omitted_rows: list[dict[str, Any]] | None = None,
) -> None:
    done = {(row["group_key"], row["candidate_id"]) for row in checkpoint_rows}
    omitted_rows = omitted_rows if omitted_rows is not None else []
    for candidate_id, role, params in _candidate_rows(group):
        if (group.key, candidate_id) in done:
            continue
        omission_reason = OMITTED_CANDIDATES.get((group.key, candidate_id))
        if omission_reason:
            omission_key = (group.key, candidate_id)
            known = {(item["group_key"], item["candidate_id"]) for item in omitted_rows}
            if omission_key not in known:
                omitted_rows.append({"group_key": group.key, "candidate_id": candidate_id,
                                     "model": group.model, "feature_set": group.feature_set,
                                     "params_json": _canonical_params(params), "reason": omission_reason})
                (RESULTS_DIR / "omitted_candidates.json").write_text(
                    json.dumps(omitted_rows, indent=2), encoding="utf-8"
                )
            print(f"Omitted for compute cost: {group.model} × {group.feature_set} / {candidate_id}", flush=True)
            continue
        check_disk_space()
        print(f"Phase 4 CV: {group.model} × {group.feature_set} / {candidate_id}", flush=True)
        scores = _evaluate_candidate(group.model, X_dev, y_dev, folds, params)
        check_disk_space()
        row = {"group_key": group.key, "candidate_id": candidate_id, "candidate_role": role,
               "model": group.model, "feature_set": group.feature_set,
               "params_json": _canonical_params(params), "cv_folds": CV_FOLDS,
               "n_development": len(y_dev), "seed": SEED, **scores}
        _append_checkpoint(checkpoint_path, checkpoint_rows, row)
        done.add((group.key, candidate_id))


def _select_group_finalists(
    groups: tuple[SearchGroup, ...], checkpoint_rows: list[dict[str, Any]],
    X_by_feature: dict[str, tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]],
    selection_rows: list[dict[str, Any]],
    selection_path: Path = SELECTION_PATH,
) -> pd.DataFrame:
    already_selected = {row["group_key"] for row in selection_rows}
    for group in groups:
        if group.key in already_selected:
            continue
        candidates = [row for row in checkpoint_rows if row["group_key"] == group.key]
        if not candidates:
            raise RuntimeError(f"No completed candidates for {group.key}.")
        cv_best = max(candidates, key=lambda row: float(row["macro_f1_mean"]))
        params = json.loads(cv_best["params_json"])
        X_dev, y_dev, X_selection, y_selection = X_by_feature[group.feature_set]
        estimator = build_baseline(group.model, seed=SEED)
        if group.model == "KNN":
            estimator.set_params(classifier__n_jobs=1)
        estimator.set_params(**params)
        start = time.perf_counter()
        with threadpool_limits(limits=1):
            estimator.fit(X_dev, y_dev)
            fit_time = time.perf_counter() - start
            start = time.perf_counter()
            predictions = estimator.predict(X_selection)
            evaluation_time = time.perf_counter() - start
        result = {
            "group_key": group.key, "model": group.model, "feature_set": group.feature_set,
            "candidate_id": cv_best["candidate_id"], "params_json": cv_best["params_json"],
            "cv_macro_f1_mean": float(cv_best["macro_f1_mean"]),
            "cv_macro_f1_std": float(cv_best["macro_f1_std"]),
            "fit_time_s": float(fit_time), "evaluation_time_s": float(evaluation_time),
        }
        for metric, score in _metrics(y_selection, predictions).items():
            result[f"selection_{metric}"] = score
        selection_rows.append(result)
        _write_table_checkpoint(selection_path, selection_rows)
        print(f"Internal selection: {group.model} × {group.feature_set} / "
              f"Macro-F1={result['selection_macro_f1']:.4f}", flush=True)
    return pd.DataFrame(selection_rows)


def _metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, float]:
    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "macro_precision": float(precision_score(y_true, y_pred, average="macro", zero_division=0)),
        "macro_recall": float(recall_score(y_true, y_pred, average="macro", zero_division=0)),
        "macro_f1": float(f1_score(y_true, y_pred, average="macro", zero_division=0)),
        "weighted_f1": float(f1_score(y_true, y_pred, average="weighted", zero_division=0)),
    }


def _write_table_checkpoint(path: Path, rows: list[dict[str, Any]]) -> None:
    temp_dir = path.parent / "tmp"
    temp_dir.mkdir(parents=True, exist_ok=True)
    temp_path = temp_dir / f"{path.stem}.{os.getpid()}.tmp"
    pd.DataFrame(rows).to_csv(temp_path, index=False)
    temp_path.replace(path)


def _save_split_metadata(dev_idx: np.ndarray, selection_idx: np.ndarray) -> None:
    split_archive_path = RESULTS_DIR / "internal_split_indices.npz"
    temp_path = RESULTS_DIR / "tmp" / "internal_split_indices.tmp.npz"
    np.savez_compressed(temp_path, development_idx=dev_idx, selection_idx=selection_idx)
    temp_path.replace(split_archive_path)
    (RESULTS_DIR / "internal_split_metadata.json").write_text(json.dumps({
        "source": "saved Phase 3 train_idx only", "selection_seed": SELECTION_SEED,
        "selection_fraction_of_training": SELECTION_FRACTION,
        "development_count": int(len(dev_idx)), "selection_count": int(len(selection_idx)),
        "overlap_count": int(len(np.intersect1d(dev_idx, selection_idx))),
        "test_indices_loaded": False, "test_rows_used": False,
    }, indent=2), encoding="utf-8")


def verify_preserved_hashes() -> dict[str, Any]:
    """Compare Phase 2/3 artifact hashes against the read-only pre-run snapshot."""
    before_path = RESULTS_DIR / "preservation_hashes_before.json"
    before = json.loads(before_path.read_text(encoding="utf-8-sig"))
    after: list[dict[str, Any]] = []
    mismatches: list[str] = []
    for item in before:
        path = ROOT / item["Path"]
        digest = hashlib.sha256()
        with path.open("rb") as handle:
            for block in iter(lambda: handle.read(1024 * 1024), b""):
                digest.update(block)
        record = {"Path": item["Path"], "SHA256": digest.hexdigest(), "Length": path.stat().st_size}
        after.append(record)
        if record["SHA256"].casefold() != item["SHA256"].casefold() or record["Length"] != item["Length"]:
            mismatches.append(item["Path"])
    (RESULTS_DIR / "preservation_hashes_after.json").write_text(json.dumps(after, indent=2), encoding="utf-8")
    report = {"preserved_file_count": len(before), "passed": not mismatches, "mismatches": mismatches}
    (RESULTS_DIR / "preservation_check.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    summary_path = RESULTS_DIR / "selected_model.json"
    if summary_path.exists():
        summary = json.loads(summary_path.read_text(encoding="utf-8"))
        summary["phase2_phase3_hash_check_passed"] = report["passed"]
        summary["preserved_file_count"] = report["preserved_file_count"]
        summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    if mismatches:
        raise RuntimeError("Phase 2/3 files changed during Phase 4: " + ", ".join(mismatches))
    return report


def run_smoke() -> dict[str, Any]:
    """Exercise candidate evaluation on synthetic data only; never load RealWaste."""
    from sklearn.datasets import make_classification

    disk = check_disk_space()
    storage = configure_d_storage()
    X, y = make_classification(n_samples=180, n_features=12, n_informative=8,
                               n_redundant=2, n_classes=3, n_clusters_per_class=1,
                               random_state=SEED)
    dev_pos, selection_pos = train_test_split(np.arange(len(y)), test_size=0.20,
                                               random_state=SELECTION_SEED, stratify=y)
    X_dev, y_dev = X[dev_pos], y[dev_pos]
    X_selection, y_selection = X[selection_pos], y[selection_pos]
    folds = make_shared_folds(y_dev)
    smoke_group = SearchGroup("Logistic Regression", "color", 1,
                              {"classifier__C": [0.1, 1.0], "classifier__class_weight": [None]})
    smoke_dir = RESULTS_DIR / "smoke"
    smoke_dir.mkdir(parents=True, exist_ok=True)
    checkpoint_path = smoke_dir / "tuning_checkpoint.csv"
    checkpoint_rows: list[dict[str, Any]] = []
    _run_group(smoke_group, X_dev, y_dev, folds, checkpoint_rows, checkpoint_path)
    selection_rows: list[dict[str, Any]] = []
    selections = _select_group_finalists((smoke_group,), checkpoint_rows,
                                         {"color": (X_dev, y_dev, X_selection, y_selection)},
                                         selection_rows, smoke_dir / "selection_checkpoint.csv")
    result = {"data": "synthetic only", "n_samples": len(y), "n_features": X.shape[1],
              "cv_folds": len(folds), "candidate_checkpoints": len(checkpoint_rows),
              "selection_rows": len(selections),
              "macro_f1_cv_mean": max(float(row["macro_f1_mean"]) for row in checkpoint_rows),
              "macro_f1_internal_selection": float(selections.iloc[0]["selection_macro_f1"]),
              "temporary_directory": tempfile.gettempdir(), "storage_environment": storage,
              "disk_preflight": disk, "passed": checkpoint_path.exists() and len(selections) == 1}
    (smoke_dir / "smoke_summary.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    if not result["passed"]:
        raise RuntimeError("Synthetic Phase 4 smoke did not produce checkpoint and selection outputs.")
    return result


def run_tuning() -> dict[str, Any]:
    """Run/resume Phase 4 candidate CV, internal selection, and train-only refit."""
    disk = check_disk_space()
    storage_env = configure_d_storage()
    groups = search_groups()
    if (RESULTS_DIR / "best_tuned_pipeline.joblib").exists():
        raise FileExistsError("Phase 4 model already exists; refusing to replace it silently.")
    train_idx = load_saved_train_indices()
    if CHECKPOINT_PATH.exists():
        checkpoint_rows = pd.read_csv(CHECKPOINT_PATH).to_dict("records")
    else:
        checkpoint_rows = []
    omitted_path = RESULTS_DIR / "omitted_candidates.json"
    omitted_rows: list[dict[str, Any]] = (
        json.loads(omitted_path.read_text(encoding="utf-8")) if omitted_path.exists() else []
    )
    phase3_hashes = json.loads((RESULTS_DIR / "preservation_hashes_before.json").read_text(encoding="utf-8-sig"))
    split_meta_path = RESULTS_DIR / "internal_split_metadata.json"
    if split_meta_path.exists():
        saved_meta = json.loads(split_meta_path.read_text(encoding="utf-8"))
        if saved_meta.get("test_rows_used") is not False:
            raise ValueError("Refusing to resume: prior run metadata does not guarantee test isolation.")
    selection_rows: list[dict[str, Any]] = (
        pd.read_csv(SELECTION_PATH).to_dict("records") if SELECTION_PATH.exists() else []
    )
    for feature_set in dict.fromkeys(group.feature_set for group in groups):
        X_train, y_train = load_one_training_feature(feature_set, train_idx)
        X_dev, y_dev, X_selection, y_selection, dev_idx, selection_idx = split_training_partition(
            X_train, y_train, train_idx
        )
        _save_split_metadata(dev_idx, selection_idx)
        del X_train, y_train
        gc.collect()
        folds = make_shared_folds(y_dev)
        if feature_set == next(iter(dict.fromkeys(g.feature_set for g in groups))):
            folds_payload = [{"train": train.tolist(), "validation": valid.tolist()} for train, valid in folds]
            (RESULTS_DIR / "cv_folds.json").write_text(json.dumps(folds_payload), encoding="utf-8")
        for group in groups:
            if group.feature_set == feature_set:
                _run_group(group, X_dev, y_dev, folds, checkpoint_rows, omitted_rows=omitted_rows)
        groups_for_feature = tuple(group for group in groups if group.feature_set == feature_set)
        _select_group_finalists(groups_for_feature, checkpoint_rows,
                                {feature_set: (X_dev, y_dev, X_selection, y_selection)},
                                selection_rows)
        del X_dev, y_dev
        del X_selection, y_selection
        gc.collect()
    selections = pd.DataFrame(selection_rows)
    # Choose only from internal selection metrics; test indices/rows are not loaded.
    selections = selections.sort_values(["selection_macro_f1", "cv_macro_f1_mean"], ascending=False)
    winner = selections.iloc[0].to_dict()
    winning_group = next(group for group in groups if group.key == winner["group_key"])
    winning_params = json.loads(winner["params_json"])
    X_train, y_train = load_one_training_feature(winning_group.feature_set, train_idx)
    best_pipeline = build_baseline(winning_group.model, seed=SEED)
    if winning_group.model == "KNN":
        best_pipeline.set_params(classifier__n_jobs=1)
    best_pipeline.set_params(**winning_params)
    with threadpool_limits(limits=1):
        best_pipeline.fit(X_train, y_train)
    model_path = RESULTS_DIR / "best_tuned_pipeline.joblib"
    joblib.dump(best_pipeline, model_path, compress=3)
    completed_random = sum(row["candidate_role"] == "random_search" for row in checkpoint_rows)
    summary = {
        "selected_model": winning_group.model, "feature_set": winning_group.feature_set,
        "params": winning_params, "internal_selection_macro_f1": float(winner["selection_macro_f1"]),
        "internal_selection_accuracy": float(winner["selection_accuracy"]),
        "phase3_test_indices_loaded": False, "test_rows_used_or_scored": False,
        "refit_rows": int(len(train_idx)), "model_path": str(model_path.relative_to(ROOT)),
        "candidate_random_settings_planned": candidate_budget(),
        "candidate_random_settings_completed": completed_random,
        "candidate_random_settings_omitted": len(omitted_rows),
        "default_reference_groups": len(groups),
        "candidate_count_total_including_references": len(checkpoint_rows),
        "cv_fit_operations_completed": len(checkpoint_rows) * CV_FOLDS,
        "omitted_candidates": omitted_rows,
        "python": sys.version.split()[0], "numpy": np.__version__,
        "pandas": pd.__version__, "scikit_learn": sklearn.__version__,
        "storage_environment": storage_env,
        "disk_preflight_before_run": disk,
        "phase3_preservation_hash_count": len(phase3_hashes),
    }
    (RESULTS_DIR / "selected_model.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    from src.experiments.tuning_reporting import write_phase4_reports
    checkpoint_frame = pd.DataFrame(checkpoint_rows)
    write_phase4_reports(checkpoint_frame, selections, omitted_candidates=omitted_rows)
    preservation = verify_preserved_hashes()
    summary["phase2_phase3_hash_check_passed"] = preservation["passed"]
    summary["preserved_file_count"] = preservation["preserved_file_count"]
    (RESULTS_DIR / "selected_model.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--smoke", action="store_true", help="Run a small synthetic-data smoke check only.")
    args = parser.parse_args()
    result = run_smoke() if args.smoke else run_tuning()
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
