"""Verified configurations for the Improvement Study's E1–E12 experiments."""

from dataclasses import dataclass
from types import MappingProxyType
from typing import Literal, Mapping


ClassifierType = Literal["rbf_svm", "extra_trees"]


@dataclass(frozen=True, slots=True)
class ExperimentConfig:
    """Immutable, declarative specification for one classical experiment."""

    experiment_id: str
    feature_combination: str
    classifier_type: ClassifierType
    classifier_parameters: Mapping[str, object]
    preprocessing_requirements: tuple[str, ...]
    expected_feature_dimension: int
    pipeline_step_names: tuple[str, str] | None = None


def _config(
    experiment_id: str,
    feature_combination: str,
    classifier_type: ClassifierType,
    classifier_parameters: dict[str, object],
    preprocessing_requirements: tuple[str, ...],
    expected_feature_dimension: int,
    pipeline_step_names: tuple[str, str] | None = None,
) -> ExperimentConfig:
    return ExperimentConfig(
        experiment_id=experiment_id,
        feature_combination=feature_combination,
        classifier_type=classifier_type,
        classifier_parameters=MappingProxyType(dict(classifier_parameters)),
        preprocessing_requirements=preprocessing_requirements,
        expected_feature_dimension=expected_feature_dimension,
        pipeline_step_names=pipeline_step_names,
    )


_SVM_PARAMS: dict[str, object] = {
    "kernel": "rbf",
    "C": 10,
    "gamma": "scale",
    "class_weight": "balanced",
}
_EXTRA_TREES_PARAMS: dict[str, object] = {
    "n_estimators": 500,
    "max_features": "sqrt",
    "class_weight": "balanced",
    "random_state": 42,
    "n_jobs": -1,
}
_SVM_PREPROCESSING = ("StandardScaler()",)
_NO_PREPROCESSING: tuple[str, ...] = ()


EXPERIMENT_CONFIGS: Mapping[str, ExperimentConfig] = MappingProxyType(
    {
        "E1": _config(
            "E1", "Color", "rbf_svm", _SVM_PARAMS, _SVM_PREPROCESSING, 60,
            ("scaler", "classifier"),
        ),
        "E2": _config(
            "E2", "Color", "extra_trees", _EXTRA_TREES_PARAMS, _NO_PREPROCESSING, 60,
        ),
        "E3": _config(
            "E3", "Color + LBP", "rbf_svm", _SVM_PARAMS, _SVM_PREPROCESSING, 70,
            ("scaler", "classifier"),
        ),
        "E4": _config(
            "E4", "Color + LBP", "extra_trees", _EXTRA_TREES_PARAMS,
            _NO_PREPROCESSING, 70,
        ),
        "E5": _config(
            "E5", "HOG", "rbf_svm",
            {**_SVM_PARAMS, "random_state": 42},
            _SVM_PREPROCESSING, 4356, ("scaler", "svm"),
        ),
        "E6": _config(
            "E6", "Color + HOG", "rbf_svm", _SVM_PARAMS, _SVM_PREPROCESSING, 4416,
            ("scaler", "svm"),
        ),
        "E7": _config(
            "E7", "Color + LBP + HOG", "rbf_svm", _SVM_PARAMS,
            _SVM_PREPROCESSING, 4426, ("scaler", "svm"),
        ),
        "E8": _config(
            "E8", "LBP", "rbf_svm", _SVM_PARAMS, _SVM_PREPROCESSING, 10,
            ("scaler", "classifier"),
        ),
        "E9": _config(
            "E9", "LBP", "extra_trees", _EXTRA_TREES_PARAMS, _NO_PREPROCESSING, 10,
        ),
        "E10": _config(
            "E10", "HOG", "extra_trees", _EXTRA_TREES_PARAMS, _NO_PREPROCESSING, 4356,
        ),
        "E11": _config(
            "E11", "Color + HOG", "extra_trees", _EXTRA_TREES_PARAMS,
            _NO_PREPROCESSING, 4416,
        ),
        "E12": _config(
            "E12", "Color + LBP + HOG", "extra_trees", _EXTRA_TREES_PARAMS,
            _NO_PREPROCESSING, 4426,
        ),
    }
)


def get_experiment_config(experiment_id: str) -> ExperimentConfig:
    """Return a verified experiment specification or reject an unknown ID."""

    if not isinstance(experiment_id, str):
        raise ValueError(f"Unknown experiment ID: {experiment_id!r}")
    key = experiment_id.strip().upper()
    try:
        return EXPERIMENT_CONFIGS[key]
    except KeyError as exc:
        raise ValueError(f"Unknown experiment ID: {experiment_id!r}") from exc
