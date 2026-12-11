"""Fixed, untuned baseline classifier definitions."""

from __future__ import annotations

from sklearn.ensemble import ExtraTreesClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression, SGDClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC


def build_baseline(model_name: str, seed: int = 42) -> Pipeline:
    """Return an explicit baseline pipeline; scaling is learned inside each CV fold."""
    definitions = {
        "Logistic Regression": (StandardScaler(), LogisticRegression(max_iter=2000, random_state=seed)),
        # Hinge-loss SGD is a linear-margin classifier and handles the 4k+ HOG
        # dimensions efficiently for the initial baseline comparisons.
        "Linear SVM": (StandardScaler(), SGDClassifier(loss="hinge", random_state=seed,
                                                         max_iter=1000, tol=1e-3, n_jobs=1)),
        "RBF SVM": (StandardScaler(), SVC(kernel="rbf")),
        "Random Forest": ("passthrough", RandomForestClassifier(n_estimators=100, random_state=seed, n_jobs=1)),
        "Extra Trees": ("passthrough", ExtraTreesClassifier(n_estimators=100, random_state=seed, n_jobs=1)),
        "KNN": (StandardScaler(), KNeighborsClassifier(n_neighbors=5, n_jobs=-1)),
    }
    if model_name not in definitions:
        raise ValueError(f"Unknown baseline model: {model_name}")
    scaler, estimator = definitions[model_name]
    return Pipeline([("scale", scaler), ("classifier", estimator)])
