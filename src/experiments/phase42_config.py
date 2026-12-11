"""Immutable, explicit candidate registry and safeguards for Phase 4.2.

Importing this module defines configurations only; it does not fit estimators.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
from sklearn.ensemble import ExtraTreesClassifier
from sklearn.feature_selection import SelectKBest, f_classif
from sklearn.linear_model import LogisticRegression, SGDClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

SEED = 42
PHASE42_PROTOCOL_VERSION = "4.2.2"
OUTER_FOLDS = 3
INNER_FOLDS = 3
GROUP_COUNTS = {"42-A": 19, "42-B": 13, "42-C": 5, "42-D": 8, "42-E": 9}
EXPECTED_CANDIDATES = 54
EXPECTED_INNER_FITS = 486
EXPECTED_OUTER_FITS = 15
EXPECTED_TOTAL_FITS = 501
OMIT_HOG_INNER_FITS = 405
OMIT_HOG_OUTER_FITS = 12
OMIT_HOG_TOTAL_FITS = 417
PILOT_MAX_IMAGES = 500
PILOT_MAX_SECONDS = 15 * 60
PILOT_MAX_PROJECTED_FIT_SECONDS = 60.0
PILOT_LARGEST_TRAIN_FOLD = 2534
PILOT_MAX_RSS_GB = 2.0
PILOT_STOP_PROCESS_RSS_GB = 1.8
PILOT_MIN_AVAILABLE_RAM_GB = 3.0
PILOT_STOP_AVAILABLE_RAM_GB = 1.5
MAX_ARTIFACT_CACHE_MB = 500
MIN_C_FREE_GB = 2.0
MIN_D_FREE_GB = 5.0
FEATURE_DIMENSIONS = {"color": 60, "color_lbp": 70, "combined": 4426, "color_hog": 4416}


@dataclass(frozen=True)
class Candidate:
    """One frozen experiment, with parameters stored as an immutable tuple."""

    candidate_id: str
    group: str
    model: str
    feature_set: str
    params: tuple[tuple[str, Any], ...]
    reference: bool = False

    def parameters(self) -> dict[str, Any]:
        return dict(self.params)


def _candidate(cid: str, group: str, model: str, feature: str,
               reference: bool = False, **params: Any) -> Candidate:
    return Candidate(cid, group, model, feature, tuple(sorted(params.items())), reference)


def _build_candidates() -> tuple[Candidate, ...]:
    candidates: list[Candidate] = []
    # 42-A: full explicit Cartesian grid (18) and the approved Phase 4 reference.
    for c in (1.0, 10.0, 100.0):
        for gamma in ("scale", 0.01, 0.1):
            for weight in (None, "balanced"):
                candidates.append(_candidate(
                    f"A-C{int(c)}-G{str(gamma).replace('.', 'p')}-W{weight or 'none'}",
                    "42-A", "RBF SVM", "color_lbp", C=c, gamma=gamma, class_weight=weight,
                ))
    candidates.append(_candidate("A-R1", "42-A", "RBF SVM", "color", True,
                                 C=10.0, gamma="scale", class_weight="balanced"))

    # 42-B: 12 KNN settings and the Phase 4 Color reference.
    for k in (5, 11, 21):
        for weights in ("uniform", "distance"):
            for p in (1, 2):
                candidates.append(_candidate(f"B-K{k}-W{weights}-P{p}", "42-B", "KNN",
                                             "color_lbp", n_neighbors=k, weights=weights, p=p))
    candidates.append(_candidate("B-R1", "42-B", "KNN", "color", True,
                                 n_neighbors=3, weights="distance", p=2))

    # 42-C: four settings at fixed tree budget, plus the Phase 4 Extra Trees reference.
    for max_features in ("sqrt", 0.5):
        for weight in (None, "balanced"):
            candidates.append(_candidate(
                f"C-MF{max_features}-W{weight or 'none'}", "42-C", "Extra Trees",
                "color_lbp", n_estimators=100, max_depth=40, max_features=max_features,
                min_samples_leaf=1, class_weight=weight,
            ))
    candidates.append(_candidate("C-R1", "42-C", "Extra Trees", "color", True,
                                 n_estimators=100, max_depth=40, max_features=0.5,
                                 min_samples_leaf=1, class_weight="balanced"))

    # 42-D: SelectKBest is inside every candidate pipeline; 'all' is passthrough.
    for model, fixed in (("Logistic Regression", {"C": 1.0}),
                         ("SGD hinge", {"alpha": 0.001})):
        for k in (256, 512, 1024, "all"):
            candidates.append(_candidate(f"D-{model.replace(' ', '')}-K{k}", "42-D",
                                         model, "combined", k=k, class_weight="balanced", **fixed))

    # 42-E: Color + HOG dimensionality and regularization comparison.
    for k in (256, 512, 1024, "all"):
        for alpha in (0.0001, 0.001):
            candidates.append(_candidate(f"E-K{k}-A{alpha}", "42-E", "SGD hinge",
                                         "color_hog", k=k, alpha=alpha,
                                         class_weight="balanced"))
    candidates.append(_candidate("E-R1", "42-E", "SGD hinge", "color", True,
                                 alpha=0.001, class_weight="balanced"))
    return tuple(candidates)


CANDIDATES = _build_candidates()
if len(CANDIDATES) != EXPECTED_CANDIDATES:
    raise RuntimeError(f"Phase 4.2 candidate registry must contain {EXPECTED_CANDIDATES} entries.")
if {group: sum(item.group == group for item in CANDIDATES) for group in GROUP_COUNTS} != GROUP_COUNTS:
    raise RuntimeError("Phase 4.2 candidate group counts do not match the approved design.")


def eligible_candidates(include_hog: bool) -> tuple[Candidate, ...]:
    """Return the frozen experiment registry, omitting 42-E and E-R1 on HOG failure."""
    return CANDIDATES if include_hog else tuple(item for item in CANDIDATES if item.group != "42-E")


def candidate_budget(include_hog: bool = True) -> dict[str, int]:
    groups = len(GROUP_COUNTS) if include_hog else len(GROUP_COUNTS) - 1
    candidates = EXPECTED_CANDIDATES if include_hog else EXPECTED_CANDIDATES - GROUP_COUNTS["42-E"]
    inner = candidates * OUTER_FOLDS * INNER_FOLDS
    outer = groups * OUTER_FOLDS
    return {"candidates": candidates, "groups": groups, "inner_fits": inner,
            "outer_fits": outer, "total_fits": inner + outer}


def fit_accounting(include_hog: bool, pilot_worker_attempted: bool = False,
                   pilot_fit_started: bool = False,
                   pilot_fit_completed: bool = False) -> dict[str, int | bool]:
    """Separate nested-CV fits from the optional, separately counted pilot fit.

    A started pilot fit counts as one attempted estimator fit even if the
    watchdog later terminates it. The approved CV budgets remain 501/417.
    """
    budget = candidate_budget(include_hog)
    pilot_count = int(bool(pilot_fit_started))
    return {
        "inner_cv_fits": budget["inner_fits"],
        "outer_refits": budget["outer_fits"],
        "nested_cv_fits": budget["total_fits"],
        "pilot_worker_attempted": bool(pilot_worker_attempted),
        "pilot_fit_started": bool(pilot_fit_started),
        "pilot_fit_completed": bool(pilot_fit_completed),
        "pilot_fit_attempts": pilot_count,
        "total_fit_attempts_including_pilot": budget["total_fits"] + pilot_count,
    }


def complexity_key(candidate: Candidate) -> tuple[object, ...]:
    """Practical predeclared simplicity preference, not a universal complexity metric.

    Prefer fewer input features first. Within each family use stronger
    regularization/smoother settings, fewer tree resources, or simpler KNN
    weighting. The family rank and final ID are deterministic policy choices,
    not claims that unlike model families have directly comparable complexity.
    """
    params = candidate.parameters()
    input_count = FEATURE_DIMENSIONS[candidate.feature_set]
    k = params.get("k", "all")
    selected_count = input_count if k == "all" else int(k)
    family_rank = {"SGD hinge": 0, "Logistic Regression": 1, "KNN": 2,
                   "RBF SVM": 3, "Extra Trees": 4}.get(candidate.model, 99)

    if candidate.model == "SGD hinge":
        family_parameters = (-float(params["alpha"]),)  # larger alpha = stronger regularization
    elif candidate.model == "Logistic Regression":
        family_parameters = (float(params["C"]),)  # smaller C = stronger regularization
    elif candidate.model == "KNN":
        family_parameters = (-int(params["n_neighbors"]),
                             0 if params["weights"] == "uniform" else 1,
                             0 if int(params["p"]) == 2 else 1)
    elif candidate.model == "RBF SVM":
        gamma = params["gamma"]
        gamma_rank = (0, 0.0) if gamma == "scale" else (1, float(gamma))
        family_parameters = (float(params["C"]), *gamma_rank)
    elif candidate.model == "Extra Trees":
        depth = params.get("max_depth")
        depth_rank = float("inf") if depth is None else float(depth)
        max_features = params.get("max_features", "sqrt")
        feature_fraction = (np.sqrt(input_count) / input_count if max_features == "sqrt"
                            else float(max_features))
        family_parameters = (depth_rank, feature_fraction,
                             int(params.get("n_estimators", 100)),
                             -int(params.get("min_samples_leaf", 1)))
    else:
        family_parameters = ()
    return (selected_count, family_rank, *family_parameters, candidate.candidate_id)


def select_within_one_se(scores: dict[str, list[float]], candidates: tuple[Candidate, ...]) -> Candidate:
    """Apply one-SE to the three shared inner folds, then use fixed complexity order.

    The anchor for the standard error is the simplest candidate among exact
    best-mean ties. SE is sample SD of that anchor's three fold scores divided
    by sqrt(3). This is a conventional one-SE heuristic; folds are not claimed
    to be independent observations or a formal confidence interval.
    """
    by_id = {item.candidate_id: item for item in candidates}
    if not scores or set(scores) - set(by_id):
        raise ValueError("Scores must refer to registered candidates.")
    means = {key: float(np.mean(values)) for key, values in scores.items() if values}
    if len(means) != len(scores) or any(not np.isfinite(v) for vs in scores.values() for v in vs):
        raise ValueError("Each candidate needs finite fold scores.")
    if any(len(values) != INNER_FOLDS for values in scores.values()):
        raise ValueError(f"One-SE selection requires exactly {INNER_FOLDS} shared inner-fold scores per candidate.")
    best_mean = max(means.values())
    exact_best = [by_id[key] for key, mean in means.items() if mean == best_mean]
    anchor = min(exact_best, key=complexity_key)
    values = scores[anchor.candidate_id]
    standard_error = float(np.std(values, ddof=1) / np.sqrt(INNER_FOLDS))
    eligible = [by_id[key] for key, mean in means.items() if mean >= best_mean - standard_error]
    return min(eligible, key=complexity_key)


def select_outer_fold_winner(finalists: tuple[Candidate, ...],
                             inner_scores: dict[str, list[float]]) -> Candidate:
    """Compare one inner-selected finalist per available group for one outer fold."""
    groups = [candidate.group for candidate in finalists]
    if len(set(groups)) != len(groups):
        raise ValueError("Outer global selection expects at most one finalist per group.")
    if set(inner_scores) != {candidate.candidate_id for candidate in finalists}:
        raise ValueError("Each outer-fold finalist must have exactly one shared inner score series.")
    return select_within_one_se(inner_scores, finalists)


def build_pipeline(candidate: Candidate, n_features: int | None = None) -> Pipeline:
    """Build a fold-local preprocessing/classifier pipeline; fitting is caller-controlled."""
    params = candidate.parameters()
    steps: list[tuple[str, Any]] = []
    if candidate.model in {"RBF SVM", "KNN", "Logistic Regression", "SGD hinge"}:
        steps.append(("scale", StandardScaler()))
    k = params.pop("k", None)
    if k is not None:
        selector = "passthrough" if k == "all" else SelectKBest(score_func=f_classif, k=int(k))
        if k != "all" and n_features is not None and int(k) > n_features:
            raise ValueError(f"k={k} exceeds input feature count {n_features}.")
        steps.append(("select", selector))
    if candidate.model == "RBF SVM":
        clf = SVC(kernel="rbf", **params)
    elif candidate.model == "KNN":
        clf = KNeighborsClassifier(n_jobs=1, **params)
    elif candidate.model == "Extra Trees":
        clf = ExtraTreesClassifier(random_state=SEED, n_jobs=1, **params)
    elif candidate.model == "Logistic Regression":
        clf = LogisticRegression(max_iter=3000, solver="lbfgs", random_state=SEED, **params)
    elif candidate.model == "SGD hinge":
        clf = SGDClassifier(loss="hinge", random_state=SEED, **params)
    else:
        raise ValueError(f"Unsupported Phase 4.2 model {candidate.model!r}.")
    steps.append(("classifier", clf))
    return Pipeline(steps)
