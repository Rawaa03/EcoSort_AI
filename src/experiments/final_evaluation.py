"""One-shot evaluation of the frozen Phase 4 pipeline on the held-out test set."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import platform
import shutil
import sys
import tempfile
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import sklearn
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_recall_fscore_support,
    precision_score,
    recall_score,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from threadpoolctl import threadpool_limits

ROOT = Path(__file__).resolve().parents[2]
RESULTS_DIR = ROOT / "results" / "phase5"
REPORTS_DIR = ROOT / "reports" / "phase5"
MODEL_PATH = ROOT / "results" / "phase4" / "best_tuned_pipeline.joblib"
MODEL_SHA256 = "fc781b3a848755d5f58c722d3b9dce39270729ac3e841a08f86d439e903b50c1"
SPLIT_PATH = ROOT / "results" / "phase3" / "split_indices.npz"
SPLIT_METADATA_PATH = ROOT / "results" / "phase3" / "split_metadata.json"
FEATURES_PATH = ROOT / "data" / "processed" / "feature_matrices.npz"
MANIFEST_PATH = ROOT / "data" / "processed" / "feature_manifest.json"
SELECTED_MODEL_PATH = ROOT / "results" / "phase4" / "selected_model.json"
EXPECTED_CLASSES = (
    "Cardboard", "Food Organics", "Glass", "Metal", "Miscellaneous Trash",
    "Paper", "Plastic", "Textile Trash", "Vegetation",
)
EXPECTED_TEST_OUTPUTS = (
    "test_predictions.csv", "test_metrics.json", "per_class_metrics.csv",
    "confusion_matrix_raw.csv", "confusion_matrix_normalized.csv",
    "evaluation_metadata.json", "preservation_hashes_before.json",
    "preservation_hashes_after.json", "preservation_check.json",
)


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def check_disk_space(min_c_gb: float = 2.0, min_d_gb: float = 5.0) -> dict[str, float]:
    """Fail closed before making outputs or accessing held-out feature rows."""
    c_free = shutil.disk_usage(Path("C:/")).free / (1024 ** 3)
    d_free = shutil.disk_usage(Path("D:/")).free / (1024 ** 3)
    if c_free < min_c_gb:
        raise RuntimeError(f"C: has {c_free:.3f} GB free; at least {min_c_gb:g} GB is required.")
    if d_free < min_d_gb:
        raise RuntimeError(f"D: has {d_free:.3f} GB free; at least {min_d_gb:g} GB is required.")
    return {"C_free_gb": round(c_free, 3), "D_free_gb": round(d_free, 3)}


def configure_d_storage() -> dict[str, str]:
    """Direct Python and plotting temporaries/caches to the Phase 5 area on D:."""
    directories = {
        "TEMP": RESULTS_DIR / "tmp", "TMP": RESULTS_DIR / "tmp", "TMPDIR": RESULTS_DIR / "tmp",
        "JOBLIB_TEMP_FOLDER": RESULTS_DIR / "joblib_tmp",
        "PYTHONPYCACHEPREFIX": RESULTS_DIR / "pycache",
        "MPLCONFIGDIR": RESULTS_DIR / "mplconfig", "XDG_CACHE_HOME": RESULTS_DIR / "cache",
    }
    for name, path in directories.items():
        path.mkdir(parents=True, exist_ok=True)
        os.environ[name] = str(path)
    tempfile.tempdir = str(directories["TEMP"])
    return {name: str(path) for name, path in directories.items()}


def _require_new_outputs(results_dir: Path = RESULTS_DIR, reports_dir: Path = REPORTS_DIR) -> None:
    existing = [str(results_dir / name) for name in EXPECTED_TEST_OUTPUTS
                if (results_dir / name).exists()]
    existing.extend(str(reports_dir / name) for name in
                    ("final_evaluation_report.md", "confusion_matrix_raw.png",
                     "confusion_matrix_normalized.png", "per_class_metrics.png")
                    if (reports_dir / name).exists())
    if existing:
        raise FileExistsError("Refusing to overwrite Phase 5 outputs: " + ", ".join(existing))


def validate_selected_pipeline(model_path: Path = MODEL_PATH) -> tuple[Pipeline, dict[str, Any]]:
    """Verify exact approved artifact identity and its fitted pipeline contract."""
    model_path = Path(model_path)
    digest = sha256_file(model_path)
    if digest.casefold() != MODEL_SHA256:
        raise ValueError(f"Selected model SHA-256 mismatch: {digest}")
    model = joblib.load(model_path)
    if not isinstance(model, Pipeline) or list(model.named_steps) != ["scale", "classifier"]:
        raise TypeError("Expected a fitted Pipeline with scale and classifier steps.")
    if not isinstance(model.named_steps["scale"], StandardScaler):
        raise TypeError("Expected the saved StandardScaler step.")
    classifier = model.named_steps["classifier"]
    if not isinstance(classifier, SVC) or classifier.kernel != "rbf":
        raise TypeError("Expected the saved RBF SVC classifier.")
    expected_params = {"C": 10.0, "gamma": "scale", "class_weight": "balanced"}
    actual_params = {name: classifier.get_params()[name] for name in expected_params}
    if actual_params != expected_params:
        raise ValueError(f"Selected model parameters differ from the approved values: {actual_params}")
    if tuple(str(label) for label in model.classes_) != EXPECTED_CLASSES:
        raise ValueError("Selected model class order differs from the RealWaste manifest.")
    if getattr(model, "n_features_in_", None) != 60:
        raise ValueError(f"Expected 60 input features; model reports {getattr(model, 'n_features_in_', None)}.")
    fitted_shape = tuple(classifier.shape_fit_)
    if fitted_shape != (3801, 60) or len(classifier.support_) >= fitted_shape[0]:
        raise ValueError(f"Unexpected fitted SVC dimensions/support vectors: {fitted_shape}.")
    selected = json.loads(SELECTED_MODEL_PATH.read_text(encoding="utf-8"))
    if (selected.get("selected_model") != "RBF SVM" or selected.get("feature_set") != "color"
            or selected.get("refit_rows") != 3801 or selected.get("test_rows_used_or_scored") is not False):
        raise ValueError("Phase 4 selected-model metadata does not match the approved model provenance.")
    manifest = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
    if tuple(manifest.get("classes", ())) != EXPECTED_CLASSES:
        raise ValueError("Feature manifest class order changed.")
    if manifest.get("feature_sets", {}).get("color", {}).get("shape") != [4752, 60]:
        raise ValueError("Color feature manifest shape is not [4752, 60].")
    return model, {
        "model_sha256": digest,
        "model_path": str(model_path.relative_to(ROOT)),
        "pipeline_steps": ["StandardScaler", "SVC"],
        "classifier": "sklearn.svm.SVC(kernel='rbf')",
        "parameters": {f"classifier__{key}": value for key, value in actual_params.items()},
        "feature_set": "color", "n_features": 60, "class_order": list(EXPECTED_CLASSES),
        "fitted_shape": list(fitted_shape), "support_vector_count": int(len(classifier.support_)),
        "refit_training_rows": int(fitted_shape[0]),
    }


def validate_saved_split(split_path: Path = SPLIT_PATH,
                         metadata_path: Path = SPLIT_METADATA_PATH,
                         expected_train_count: int = 3801,
                         expected_test_count: int = 951,
                         expected_n_samples: int = 4752) -> tuple[np.ndarray, np.ndarray, dict[str, str]]:
    """Read and validate index arrays only; does not load labels or feature rows."""
    split_path, metadata_path = Path(split_path), Path(metadata_path)
    with np.load(split_path, allow_pickle=False) as archive:
        if set(archive.files) != {"train_idx", "test_idx"}:
            raise ValueError("Saved split must contain exactly train_idx and test_idx.")
        train_idx = np.asarray(archive["train_idx"], dtype=np.int64)
        test_idx = np.asarray(archive["test_idx"], dtype=np.int64)
    meta = json.loads(metadata_path.read_text(encoding="utf-8"))
    if (train_idx.shape != (expected_train_count,) or test_idx.shape != (expected_test_count,)
            or meta.get("n_samples") != expected_n_samples or meta.get("train_count") != expected_train_count
            or meta.get("test_count") != expected_test_count or meta.get("seed") != 42
            or meta.get("test_size") != 0.2):
        raise ValueError("Saved Phase 3 split metadata or dimensions changed.")
    all_indices = np.concatenate((train_idx, test_idx))
    if (len(np.unique(train_idx)) != len(train_idx) or len(np.unique(test_idx)) != len(test_idx)
            or np.intersect1d(train_idx, test_idx).size
            or not np.array_equal(np.sort(all_indices), np.arange(expected_n_samples))):
        raise ValueError("Saved split has duplicates, overlap, or missing/out-of-range indices.")
    return train_idx, test_idx, {
        "split_sha256": sha256_file(split_path),
        "split_metadata_sha256": sha256_file(metadata_path),
    }


def load_test_color_rows(test_idx: np.ndarray, features_path: Path = FEATURES_PATH) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Load only X_color, labels, and paths, then select held-out rows."""
    with np.load(features_path, allow_pickle=False) as archive:
        required = {"X_color", "y", "image_paths"}
        if not required.issubset(archive.files):
            raise ValueError(f"Feature archive is missing required keys: {sorted(required - set(archive.files))}")
        # Compressed NPZ members are decompressed one member at a time; no other X_* block is accessed.
        X_color = archive["X_color"]
        labels = archive["y"]
        paths = archive["image_paths"]
    if X_color.shape != (4752, 60) or labels.shape != (4752,) or paths.shape != (4752,):
        raise ValueError("Feature matrix, labels, or image paths do not match the saved dataset dimensions.")
    if not np.isfinite(X_color).all():
        raise ValueError("Color features contain NaN or infinite values.")
    if set(labels.tolist()) != set(EXPECTED_CLASSES):
        raise ValueError("Observed labels do not match the fixed nine-class order.")
    X_test = np.asarray(X_color[test_idx], dtype=np.float32).copy()
    y_test = np.asarray(labels[test_idx]).copy()
    test_paths = np.asarray(paths[test_idx]).astype(str)
    if len(set(test_paths.tolist())) != len(test_paths):
        raise ValueError("Duplicate test image paths found.")
    if len(X_test) != 951 or not np.isfinite(X_test).all():
        raise ValueError("Selected test feature rows are invalid.")
    return X_test, y_test, test_paths


def calculate_test_metrics(y_true: np.ndarray, y_pred: np.ndarray,
                           class_names: tuple[str, ...] = EXPECTED_CLASSES
                           ) -> tuple[dict[str, float | int], pd.DataFrame, np.ndarray, np.ndarray]:
    """Calculate fixed-label aggregate/per-class metrics and raw/row-normalized confusion matrices."""
    if len(y_true) != len(y_pred) or not len(y_true):
        raise ValueError("True labels and predictions must have equal, non-zero lengths.")
    if not set(np.asarray(y_true).tolist()).issubset(class_names):
        raise ValueError("True labels include a class outside the fixed class list.")
    if not set(np.asarray(y_pred).tolist()).issubset(class_names):
        raise ValueError("Predictions include a class outside the fixed class list.")
    metrics: dict[str, float | int] = {
        "sample_count": int(len(y_true)),
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "macro_precision": float(precision_score(y_true, y_pred, labels=class_names,
                                                  average="macro", zero_division=0)),
        "macro_recall": float(recall_score(y_true, y_pred, labels=class_names,
                                            average="macro", zero_division=0)),
        "macro_f1": float(f1_score(y_true, y_pred, labels=class_names,
                                    average="macro", zero_division=0)),
        "weighted_f1": float(f1_score(y_true, y_pred, labels=class_names,
                                       average="weighted", zero_division=0)),
    }
    precision, recall, f1, support = precision_recall_fscore_support(
        y_true, y_pred, labels=class_names, zero_division=0
    )
    per_class = pd.DataFrame({"class": class_names, "precision": precision, "recall": recall,
                              "f1": f1, "support": support.astype(int)})
    raw = confusion_matrix(y_true, y_pred, labels=class_names)
    row_totals = raw.sum(axis=1, keepdims=True)
    normalized = np.divide(raw, row_totals, out=np.zeros_like(raw, dtype=float), where=row_totals != 0)
    return metrics, per_class, raw, normalized


def _save_csv_new(frame: pd.DataFrame, path: Path) -> None:
    temporary = path.with_name(path.name + ".pending")
    frame.to_csv(temporary, index=False)
    with temporary.open("rb") as source, path.open("xb") as destination:
        shutil.copyfileobj(source, destination)
    temporary.unlink()


def _save_json_new(value: dict[str, Any], path: Path) -> None:
    with path.open("x", encoding="utf-8") as handle:
        json.dump(value, handle, indent=2, ensure_ascii=False)


def protected_artifact_paths(root: Path = ROOT) -> list[Path]:
    """Enumerate Phase 2/3/4 deliverables, excluding caches and temporary storage."""
    root = Path(root)
    candidates: list[Path] = []
    candidates.extend(path for path in (root / "data" / "processed").glob("*") if path.is_file())
    candidates.extend([root / "reports" / "feature_diagnostics.png"])
    for folder in (root / "results" / "phase3", root / "reports" / "phase3",
                   root / "reports" / "phase4"):
        candidates.extend(path for path in folder.rglob("*") if path.is_file())
    excluded_dirs = {"cache", "joblib_tmp", "mplconfig", "pip_cache", "pycache", "tmp"}
    phase4_results = root / "results" / "phase4"
    candidates.extend(path for path in phase4_results.rglob("*") if path.is_file()
                      and not excluded_dirs.intersection(path.relative_to(phase4_results).parts))
    return sorted(set(path for path in candidates if path.exists()))


def snapshot_protected_artifacts(destination: Path, root: Path = ROOT) -> dict[str, Any]:
    records = [{"path": str(path.relative_to(root)), "sha256": sha256_file(path),
                "size_bytes": path.stat().st_size} for path in protected_artifact_paths(root)]
    payload = {"file_count": len(records), "files": records}
    _save_json_new(payload, destination)
    return payload


def verify_protected_artifacts(before_path: Path, after_path: Path, check_path: Path,
                               root: Path = ROOT) -> dict[str, Any]:
    before = json.loads(Path(before_path).read_text(encoding="utf-8"))
    current_paths = protected_artifact_paths(root)
    current = {str(path.relative_to(root)): {"sha256": sha256_file(path),
               "size_bytes": path.stat().st_size} for path in current_paths}
    before_map = {item["path"]: {"sha256": item["sha256"], "size_bytes": item["size_bytes"]}
                  for item in before["files"]}
    mismatches = sorted(path for path in set(before_map) | set(current)
                        if before_map.get(path) != current.get(path))
    _save_json_new({"file_count": len(current), "files": [
        {"path": path, **current[path]} for path in sorted(current)]}, after_path)
    check = {"preserved_file_count": len(before_map), "passed": not mismatches,
             "mismatches": mismatches}
    _save_json_new(check, check_path)
    return check


def _plot_confusion(matrix: np.ndarray, class_names: tuple[str, ...], path: Path,
                    normalized: bool, reports_dir: Path) -> None:
    fig, ax = plt.subplots(figsize=(10, 8))
    image = ax.imshow(matrix, interpolation="nearest", cmap="Blues", vmin=0,
                      vmax=1 if normalized else None)
    fig.colorbar(image, ax=ax, fraction=0.046, pad=0.04,
                 label="Proportion de la classe réelle" if normalized else "Nombre d'images")
    ax.set(xticks=np.arange(len(class_names)), yticks=np.arange(len(class_names)),
           xticklabels=class_names, yticklabels=class_names,
           xlabel="Classe prédite", ylabel="Classe réelle",
           title="Matrice de confusion normalisée par vraie classe" if normalized
           else "Matrice de confusion — nombres bruts")
    plt.setp(ax.get_xticklabels(), rotation=40, ha="right", rotation_mode="anchor")
    threshold = float(np.max(matrix)) / 2 if np.size(matrix) else 0
    for row in range(matrix.shape[0]):
        for col in range(matrix.shape[1]):
            value = f"{matrix[row, col]:.2f}" if normalized else str(int(matrix[row, col]))
            ax.text(col, row, value, ha="center", va="center",
                    color="white" if matrix[row, col] > threshold else "black", fontsize=8)
    fig.tight_layout()
    fig.savefig(path, dpi=160)
    plt.close(fig)


def _write_report(metrics: dict[str, Any], per_class: pd.DataFrame, raw: np.ndarray,
                  normalized: np.ndarray, metadata: dict[str, Any], reports_dir: Path) -> None:
    raw_df = pd.DataFrame(raw, index=EXPECTED_CLASSES, columns=EXPECTED_CLASSES)
    errors = []
    for row, true_class in enumerate(EXPECTED_CLASSES):
        confusions = [(EXPECTED_CLASSES[col], int(raw[row, col])) for col in range(len(EXPECTED_CLASSES))
                      if col != row and raw[row, col] > 0]
        if confusions:
            common = sorted(confusions, key=lambda value: value[1], reverse=True)[:3]
            errors.append(f"- {true_class} : " + ", ".join(f"{name} ({count})" for name, count in common))
    table_columns = ["class", "precision", "recall", "f1", "support"]
    per_class_table = [
        "| Classe | Précision | Rappel | F1 | Support |",
        "| --- | ---: | ---: | ---: | ---: |",
    ]
    per_class_table.extend(
        f"| {row['class']} | {row['precision']:.4f} | {row['recall']:.4f} | "
        f"{row['f1']:.4f} | {int(row['support'])} |"
        for _, row in per_class[table_columns].iterrows()
    )
    report = [
        "# Phase 5 — évaluation finale sur le test tenu à part", "",
        "Le pipeline gelé de Phase 4 a été évalué une fois sur le split de test Phase 3. Aucun entraînement, réglage ou choix de modèle n'a été fait à partir de ces résultats.", "",
        "## Modèle et protocole", "",
        f"- Modèle : {metadata['model']['classifier']} avec `StandardScaler`.",
        f"- Paramètres : `{json.dumps(metadata['model']['parameters'], sort_keys=True)}`.",
        f"- Nombre de lignes test : {metrics['sample_count']}.",
        f"- Temps total de prédiction : {metadata['prediction_time_seconds']:.6f} s ({metadata['prediction_time_ms_per_image']:.4f} ms/image).", "",
        "## Résultats agrégés", "",
        "| Métrique | Score |", "| --- | ---: |",
        f"| Accuracy | {metrics['accuracy']:.4f} |",
        f"| Macro Precision | {metrics['macro_precision']:.4f} |",
        f"| Macro Recall | {metrics['macro_recall']:.4f} |",
        f"| Macro-F1 (métrique principale) | {metrics['macro_f1']:.4f} |",
        f"| Weighted F1 | {metrics['weighted_f1']:.4f} |", "",
        "Macro signifie que chaque classe a le même poids; weighted pondère chaque score de classe par son support.", "",
        "## Résultats par classe", "", *per_class_table, "",
        "## Matrice de confusion et erreurs", "",
        "Les lignes représentent les vraies classes et les colonnes les prédictions. Les valeurs brutes et les proportions normalisées par ligne sont fournies en CSV et en figure.", "",
        *(errors if errors else ["Aucune erreur de classe hors diagonale n'a été observée."]), "",
        "Les erreurs peuvent être inspectées via `results/phase5/test_predictions.csv` et les chemins relatifs. Cette inspection décrit les limites du modèle; elle ne doit pas servir à le modifier ou à le régler sur le test.", "",
        "## Comparaison avec les phases précédentes", "",
        "Phase 3 rapportait des scores moyens de validation croisée sur les 3 801 lignes d'entraînement; son meilleur score était Extra Trees × Color, Macro-F1 0,7082. Phase 4 a utilisé des plis de développement et une partition interne pour sélectionner un modèle; le Macro-F1 0,7336 de RBF SVM × Color est un score de sélection susceptible d'être optimiste. Ces protocoles ne sont pas directement comparables à cette unique évaluation sur le test. Le score Phase 5 est l'estimation finale sur le split réservé, pas une preuve de performance sur toute autre source d'images.", "",
        "## Reproductibilité et limites", "",
        f"- Empreinte modèle : `{metadata['model']['model_sha256']}`.",
        f"- Empreinte split : `{metadata['split']['split_sha256']}`.",
        f"- Empreinte archive caractéristiques : `{metadata['feature_archive_sha256']}`.",
        f"- Empreinte prédictions sauvegardées : `{metadata['predictions_sha256']}`.",
        f"- Espace libre après exécution : C: {metadata['disk_after']['C_free_gb']} Go; D: {metadata['disk_after']['D_free_gb']} Go.",
        "- Le résultat concerne RealWaste et le split enregistré; les erreurs observées ne doivent pas entraîner une optimisation sur ce test.",
    ]
    (reports_dir / "final_evaluation_report.md").write_text("\n".join(report) + "\n", encoding="utf-8")


def evaluate_saved_model() -> dict[str, Any]:
    """Run the one authorized real test evaluation; predictions are persisted first."""
    disk_before = check_disk_space()
    _require_new_outputs()
    storage = configure_d_storage()
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    # Establish immutable snapshots before loading any held-out feature rows.
    hashes_before = RESULTS_DIR / "preservation_hashes_before.json"
    snapshot = snapshot_protected_artifacts(hashes_before)
    model, model_info = validate_selected_pipeline()
    train_idx, test_idx, split_hashes = validate_saved_split()
    X_test, y_test, test_paths = load_test_color_rows(test_idx)
    if len(train_idx) != model_info["refit_training_rows"]:
        raise ValueError("Frozen model training size does not match the saved training split.")

    start = time.perf_counter()
    with threadpool_limits(limits=1):
        predictions = model.predict(X_test)
    prediction_seconds = time.perf_counter() - start

    # Persist the complete prediction ledger immediately after the only predict call.
    predictions_path = RESULTS_DIR / "test_predictions.csv"
    _save_csv_new(pd.DataFrame({"image_path": test_paths, "y_true": y_test,
                                "y_pred": predictions}), predictions_path)
    predictions_hash = sha256_file(predictions_path)

    metrics, per_class, raw, normalized = calculate_test_metrics(y_test, predictions)
    _save_json_new(metrics, RESULTS_DIR / "test_metrics.json")
    _save_csv_new(per_class, RESULTS_DIR / "per_class_metrics.csv")
    raw_frame = pd.DataFrame(raw, index=EXPECTED_CLASSES, columns=EXPECTED_CLASSES).rename_axis("true_class")
    normalized_frame = pd.DataFrame(normalized, index=EXPECTED_CLASSES,
                                    columns=EXPECTED_CLASSES).rename_axis("true_class")
    _save_csv_new(raw_frame.reset_index(), RESULTS_DIR / "confusion_matrix_raw.csv")
    _save_csv_new(normalized_frame.reset_index(), RESULTS_DIR / "confusion_matrix_normalized.csv")

    _plot_confusion(raw, EXPECTED_CLASSES, REPORTS_DIR / "confusion_matrix_raw.png", False, REPORTS_DIR)
    _plot_confusion(normalized, EXPECTED_CLASSES,
                    REPORTS_DIR / "confusion_matrix_normalized.png", True, REPORTS_DIR)
    fig, ax = plt.subplots(figsize=(12, 5))
    per_class.set_index("class")[["recall", "f1"]].plot(kind="bar", ax=ax, ylim=(0, 1))
    ax.set_ylabel("Score")
    ax.set_title("EcoSort AI — rappel et F1 par classe")
    ax.grid(axis="y", alpha=0.25)
    fig.tight_layout()
    fig.savefig(REPORTS_DIR / "per_class_metrics.png", dpi=160)
    plt.close(fig)

    disk_after = check_disk_space()
    metadata: dict[str, Any] = {
        "evaluated_at_utc": datetime.now(timezone.utc).isoformat(),
        "protocol": "single evaluation of frozen Phase 4 model on saved Phase 3 test indices",
        "model": model_info,
        "split": {**split_hashes, "train_count": len(train_idx), "test_count": len(test_idx),
                  "seed": 42, "test_size": 0.2, "indices_disjoint": True,
                  "all_rows_covered": True},
        "feature_set": "color", "features_shape": list(X_test.shape),
        "class_order": list(EXPECTED_CLASSES), "feature_archive_sha256": sha256_file(FEATURES_PATH),
        "feature_manifest_sha256": sha256_file(MANIFEST_PATH),
        "predictions_sha256": predictions_hash,
        "prediction_time_seconds": prediction_seconds,
        "prediction_time_ms_per_image": prediction_seconds * 1000 / len(test_idx),
        "software": {"python": platform.python_version(), "numpy": np.__version__,
                     "pandas": pd.__version__, "scikit_learn": sklearn.__version__,
                     "matplotlib": matplotlib.__version__},
        "hardware": {"platform": platform.platform(), "processor": platform.processor(),
                     "logical_cpu_count": os.cpu_count()},
        "storage_environment": storage, "disk_before": disk_before, "disk_after": disk_after,
        "preservation_snapshot_file_count": snapshot["file_count"],
        "fit_or_tuning_performed": False,
        "test_used_for_model_selection": False,
    }
    _save_json_new(metadata, RESULTS_DIR / "evaluation_metadata.json")
    _write_report(metrics, per_class, raw, normalized, metadata, REPORTS_DIR)
    preservation = verify_protected_artifacts(
        hashes_before, RESULTS_DIR / "preservation_hashes_after.json",
        RESULTS_DIR / "preservation_check.json",
    )
    if not preservation["passed"]:
        raise RuntimeError("Protected Phase 2/3/4 artifacts changed: " + ", ".join(preservation["mismatches"]))
    return {"metrics": metrics, "per_class": per_class.to_dict("records"),
            "preservation": preservation, "prediction_time_seconds": prediction_seconds}


def synthetic_smoke(output_dir: Path = RESULTS_DIR / "smoke") -> dict[str, Any]:
    """Exercise the prediction/metrics path on synthetic data, never RealWaste."""
    from sklearn.datasets import make_classification

    output_dir.mkdir(parents=True, exist_ok=True)
    smoke_path = output_dir / "synthetic_smoke.json"
    if smoke_path.exists():
        raise FileExistsError(f"Refusing to overwrite {smoke_path}")
    X, y = make_classification(n_samples=180, n_features=12, n_informative=8,
                               n_redundant=2, n_classes=3, n_clusters_per_class=1,
                               random_state=42)
    classes = ("class_0", "class_1", "class_2")
    labels = np.asarray(classes)[y]
    model = Pipeline([("scale", StandardScaler()),
                      ("classifier", SVC(kernel="rbf", C=10, gamma="scale",
                                          class_weight="balanced"))])
    model.fit(X[:120], labels[:120])  # synthetic-only model; the saved Phase 4 model is never fitted.
    predictions = model.predict(X[120:])
    metrics, per_class, raw, normalized = calculate_test_metrics(labels[120:], predictions, classes)
    if raw.shape != (3, 3) or normalized.shape != (3, 3) or len(per_class) != 3:
        raise AssertionError("Synthetic smoke evaluation returned unexpected dimensions.")
    result = {"synthetic_only": True, "n_train": 120, "n_evaluation": 60,
              "metrics": metrics, "temporary_directory": str(RESULTS_DIR / "tmp")}
    _save_json_new(result, smoke_path)
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--smoke", action="store_true", help="run synthetic-only smoke check")
    mode.add_argument("--evaluate", action="store_true", help="evaluate the frozen model once on held-out test")
    args = parser.parse_args()
    check_disk_space()
    configure_d_storage()
    if args.smoke:
        print(json.dumps(synthetic_smoke(), indent=2))
    else:
        print(json.dumps(evaluate_saved_model(), indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
