"""Run untuned, leakage-safe baseline cross-validation experiments."""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import sklearn
from sklearn.metrics import f1_score, make_scorer, precision_score, recall_score
from sklearn.model_selection import StratifiedKFold, cross_validate
from threadpoolctl import threadpool_limits

from src.experiments.data import FEATURE_KEYS, load_feature_dataset
from src.experiments.reporting import METRICS, write_outputs, write_report
from src.experiments.split import SEED, make_split, save_split
from src.models.classifiers import build_baseline

ROOT = Path(__file__).resolve().parents[2]
RESULTS_DIR, REPORTS_DIR = ROOT / "results" / "phase3", ROOT / "reports" / "phase3"
SCORING = {
    "accuracy": "accuracy",
    "macro_precision": make_scorer(precision_score, average="macro", zero_division=0),
    "macro_recall": make_scorer(recall_score, average="macro", zero_division=0),
    "macro_f1": make_scorer(f1_score, average="macro", zero_division=0),
    "weighted_f1": make_scorer(f1_score, average="weighted", zero_division=0),
}
ALL_MODELS = ("Logistic Regression", "Linear SVM", "RBF SVM", "Random Forest", "Extra Trees", "KNN")
FEATURE_SETS = ("color", "lbp", "hog", "combined")


def write_experiment_metadata(omissions: list[str]) -> None:
    """Persist the fixed protocol and software versions alongside the measured table."""
    (RESULTS_DIR / "experiment_metadata.json").write_text(json.dumps({
        "seed": SEED, "test_size": 0.20,
        "cv": "StratifiedKFold(n_splits=3, shuffle=True, random_state=42)",
        "train_indices_only_for_cv": True, "test_indices_used_for_scoring": False,
        "scikit_learn": sklearn.__version__, "models": ALL_MODELS,
        "planned_feature_sets": FEATURE_SETS,
        "linear_svm_implementation": "SGDClassifier(loss='hinge', max_iter=1000, tol=1e-3)",
        "baseline_parameters": {
            "Logistic Regression": {"max_iter": 2000, "scaler": "StandardScaler"},
            "Linear SVM": {"estimator": "SGDClassifier", "loss": "hinge", "max_iter": 1000,
                           "tol": 1e-3, "scaler": "StandardScaler"},
            "RBF SVM": {"kernel": "rbf", "scaler": "StandardScaler"},
            "Random Forest": {"n_estimators": 100, "n_jobs": 1, "scaler": "none"},
            "Extra Trees": {"n_estimators": 100, "n_jobs": 1, "scaler": "none"},
            "KNN": {"n_neighbors": 5, "scaler": "StandardScaler"},
        },
        "python": sys.version.split()[0], "numpy": np.__version__, "pandas": pd.__version__,
        "class_weight": "not varied in initial baseline", "pca": "not used in initial baseline",
        "evaluated_runs": len(pd.read_csv(RESULTS_DIR / "baseline_results.csv")),
        "omissions": omissions,
    }, indent=2), encoding="utf-8")


def _speed_probe(matrix: np.ndarray, seed: int) -> tuple[float, float, float]:
    """Measure approximate KNN query cost on deterministic subsamples, not a score."""
    rng = np.random.default_rng(seed)
    order = rng.permutation(len(matrix))
    train = matrix[order[:500]]
    query = matrix[order[500:600]]
    from sklearn.preprocessing import StandardScaler
    scaler = StandardScaler()
    started = time.perf_counter()
    scaler.fit(train)
    model = build_baseline("KNN")
    # Use the fitted benchmark scaler explicitly for a representative nearest-neighbor query.
    model.named_steps["scale"] = scaler
    model.fit(train, np.arange(len(train)) % 9)
    fit_s = time.perf_counter() - started
    started = time.perf_counter()
    model.predict(query)
    predict_s = time.perf_counter() - started
    estimated_queries = 3800
    projected_s = predict_s * estimated_queries / len(query)
    return fit_s, predict_s, projected_s


def run(overwrite: bool = False) -> pd.DataFrame:
    dataset = load_feature_dataset(ROOT / "data/processed/feature_matrices.npz",
                                   ROOT / "data/processed/feature_manifest.json")
    train_idx, test_idx = make_split(dataset.labels)
    split_path, split_metadata = RESULTS_DIR / "split_indices.npz", RESULTS_DIR / "split_metadata.json"
    expected_artifacts = [split_path, split_metadata, RESULTS_DIR / "feasibility_probes.jsonl",
                          RESULTS_DIR / "baseline_results.csv", RESULTS_DIR / "comparison_by_feature.csv",
                          RESULTS_DIR / "macro_f1_by_feature.csv", RESULTS_DIR / "accuracy_by_feature.csv",
                          RESULTS_DIR / "baseline_results_partial.csv", RESULTS_DIR / "experiment_metadata.json",
                          REPORTS_DIR / "macro_f1_comparison.png", REPORTS_DIR / "accuracy_comparison.png",
                          REPORTS_DIR / "baseline_report.md"]
    existing = [path for path in expected_artifacts if path.exists()]
    resumable_names = {"baseline_results_partial.csv", "split_indices.npz", "split_metadata.json",
                       "feasibility_probes.jsonl"}
    final_artifacts = [path for path in existing if path.name not in resumable_names]
    if final_artifacts and not overwrite:
        raise FileExistsError("Final Phase 3 artifacts already exist; rerun with --overwrite: " +
                              ", ".join(str(path.relative_to(ROOT)) for path in final_artifacts))
    if overwrite:
        for path in existing:
            path.unlink()
    if split_path.exists() and split_metadata.exists():
        saved_split = np.load(split_path, allow_pickle=False)
        if not (np.array_equal(saved_split["train_idx"], train_idx) and
                np.array_equal(saved_split["test_idx"], test_idx)):
            raise ValueError("Saved split differs from the deterministic seed-42 split.")
    else:
        save_split(train_idx, test_idx, RESULTS_DIR, len(dataset.labels))
    y_train = dataset.labels[train_idx]
    cv = StratifiedKFold(n_splits=3, shuffle=True, random_state=SEED)
    folds = list(cv.split(np.zeros(len(y_train)), y_train))
    omissions: list[str] = []
    planned = [(m, f) for f in FEATURE_SETS for m in ALL_MODELS
               if m != "RBF SVM" or f in ("color", "lbp")]
    probe_path = RESULTS_DIR / "feasibility_probes.jsonl"
    previous_probes: dict[str, dict[str, object]] = {}
    if probe_path.exists():
        for line in probe_path.read_text(encoding="utf-8").splitlines():
            probe = json.loads(line)
            previous_probes[probe["feature_set"]] = probe
    current_probes: list[dict[str, object]] = []
    for feature in ("hog", "combined"):
        if feature in previous_probes:
            probe = previous_probes[feature]
            fit_s, predict_s = float(probe["fit_time_s"]), float(probe["query_time_s"])
            projected_s = float(probe["projected_full_fold_query_time_s"])
        else:
            fit_s, predict_s, projected_s = _speed_probe(dataset.matrices[feature][train_idx], SEED)
            probe = {"model": "KNN", "feature_set": feature, "probe_train_samples": 500,
                     "probe_query_samples": 100, "fit_time_s": fit_s, "query_time_s": predict_s,
                     "projected_full_fold_query_time_s": projected_s}
        current_probes.append(probe)
        if projected_s > 90:
            planned.remove(("KNN", feature))
            omissions.append(f"KNN × {feature.upper()} omis après micro-benchmark : temps de prédiction extrapolé ~{projected_s:.1f} s par pli (seuil pratique fixé à 90 s); fit {fit_s:.2f} s, 100 requêtes {predict_s:.2f} s.")
    probe_path.write_text("\n".join(json.dumps(item) for item in current_probes) + "\n", encoding="utf-8")
    # RBF on HOG/Combined is excluded by design: a multiclass kernel SVC needs pairwise
    # kernels over thousands of samples and several thousand dimensions; no expensive fit attempted.
    omissions += ["RBF SVM × HOG et Combined non tentés : calcul du noyau et stratégie multiclasses potentiellement coûteux à 3 800 échantillons et 4 356/4 426 dimensions; périmètre initial volontairement limité à Color/LBP."]
    partial_path = RESULTS_DIR / "baseline_results_partial.csv"
    records: list[dict[str, object]] = pd.read_csv(partial_path).to_dict("records") if partial_path.exists() else []
    completed = {(str(row["model"]), str(row["feature_set"])) for row in records}
    for model_name, feature_name in planned:
        if (model_name, feature_name) in completed:
            continue
        print(f"Baseline CV: {model_name} × {feature_name} …", flush=True)
        with threadpool_limits(limits=1):
            result = cross_validate(build_baseline(model_name, SEED), dataset.matrices[feature_name][train_idx], y_train,
                                    cv=folds, scoring=SCORING, n_jobs=1, return_train_score=False, error_score="raise")
        row: dict[str, object] = {"model": model_name, "feature_set": feature_name, "cv_folds": 3,
                                  "n_train": len(train_idx), "seed": SEED}
        for metric in SCORING:
            values = result[f"test_{metric}"]
            row[f"{metric}_mean"], row[f"{metric}_std"] = float(np.mean(values)), float(np.std(values, ddof=1))
        row["fit_time_mean_s"] = float(np.mean(result["fit_time"]))
        row["evaluation_time_mean_s"] = float(np.mean(result["score_time"]))
        records.append(row)
        partial = pd.DataFrame(records)
        RESULTS_DIR.mkdir(parents=True, exist_ok=True)
        partial.to_csv(RESULTS_DIR / "baseline_results_partial.csv", index=False)
    results = pd.DataFrame(records)
    results.insert(0, "scikit_learn_version", sklearn.__version__)
    write_outputs(results, RESULTS_DIR, REPORTS_DIR)
    (RESULTS_DIR / "baseline_results_partial.csv").unlink(missing_ok=True)
    write_report(results, omissions, REPORTS_DIR / "baseline_report.md")
    write_experiment_metadata(omissions)
    print(results.sort_values("macro_f1_mean", ascending=False)[["model", "feature_set", "macro_f1_mean", "accuracy_mean", "fit_time_mean_s", "evaluation_time_mean_s"]].to_string(index=False))
    return results


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--overwrite", action="store_true", help="Replace existing Phase 3 split and report artifacts.")
    args = parser.parse_args()
    run(overwrite=args.overwrite)


if __name__ == "__main__":
    main()
