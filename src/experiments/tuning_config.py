"""Phase 4 finite search spaces and reproducible candidate sampling."""

from __future__ import annotations

from dataclasses import dataclass

from sklearn.model_selection import ParameterGrid

from src.models.classifiers import build_baseline

SEED = 42
SELECTION_SEED = 43
CV_FOLDS = 3
SELECTION_FRACTION = 0.20


@dataclass(frozen=True)
class SearchGroup:
    model: str
    feature_set: str
    candidate_count: int
    parameter_space: dict[str, list[object]]

    @property
    def key(self) -> str:
        return f"{self.model.lower().replace(' ', '_')}__{self.feature_set}"


def _space(model: str, feature_set: str) -> dict[str, list[object]]:
    if model in ("Extra Trees", "Random Forest"):
        max_features = ["sqrt", 0.5] if feature_set == "combined" else ["sqrt", 0.5, 1.0]
        return {
            "classifier__n_estimators": [50, 100, 150],
            "classifier__max_features": max_features,
            "classifier__max_depth": [None, 20, 40],
            "classifier__min_samples_leaf": [1, 2, 4],
            "classifier__class_weight": [None, "balanced"],
        }
    if model == "RBF SVM":
        return {
            "classifier__C": [0.1, 1.0, 10.0, 100.0],
            "classifier__gamma": ["scale", 0.001, 0.01, 0.1],
            "classifier__class_weight": [None, "balanced"],
        }
    if model == "Logistic Regression":
        return {
            "classifier__C": [0.01, 0.1, 1.0, 10.0, 100.0],
            "classifier__class_weight": [None, "balanced"],
        }
    if model == "Linear SVM":
        return {
            "classifier__alpha": [1e-5, 1e-4, 1e-3, 1e-2],
            "classifier__class_weight": [None, "balanced"],
        }
    if model == "KNN":
        return {
            "classifier__n_neighbors": [3, 5, 9, 15, 21],
            "classifier__weights": ["uniform", "distance"],
            "classifier__p": [1, 2],
        }
    raise ValueError(f"No tuning space defined for {model!r}.")


_GROUPS = (
    ("Extra Trees", "color", 8),
    ("Extra Trees", "lbp", 4),
    ("Random Forest", "color", 6),
    ("Random Forest", "combined", 4),
    ("RBF SVM", "color", 8),
    ("RBF SVM", "lbp", 4),
    ("Logistic Regression", "color", 6),
    ("Logistic Regression", "combined", 4),
    ("Linear SVM", "color", 4),
    ("Linear SVM", "combined", 2),
    ("KNN", "color", 6),
)


def search_groups() -> tuple[SearchGroup, ...]:
    groups = tuple(SearchGroup(model, feature, count, _space(model, feature))
                   for model, feature, count in _GROUPS)
    for group in groups:
        available = len(ParameterGrid(group.parameter_space))
        defaults = build_baseline(group.model).get_params(deep=True)
        default_candidate = {key: defaults[key] for key in group.parameter_space}
        unique_available = sum(candidate != default_candidate
                               for candidate in ParameterGrid(group.parameter_space))
        if group.candidate_count > unique_available:
            raise ValueError(f"Search budget exceeds unique non-default settings for {group.key} ({available} total).")
    return groups


def sampled_candidates(group: SearchGroup, seed: int = SEED) -> list[dict[str, object]]:
    """Return deterministic, unique, non-default candidates from a finite grid."""
    all_candidates = list(ParameterGrid(group.parameter_space))
    defaults = build_baseline(group.model).get_params(deep=True)
    baseline = {key: defaults[key] for key in group.parameter_space}
    eligible = [candidate for candidate in all_candidates if candidate != baseline]
    # ParameterGrid order is deterministic; a local RNG samples without replacement.
    import random
    rng = random.Random(f"{seed}:{group.key}")
    return rng.sample(eligible, group.candidate_count)


def candidate_budget() -> int:
    return sum(group.candidate_count for group in search_groups())
