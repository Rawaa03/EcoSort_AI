"""Factories for constructing, but never fitting, study estimators."""

from sklearn.ensemble import ExtraTreesClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

from .configurations import ExperimentConfig, get_experiment_config


def create_model(experiment: str | ExperimentConfig) -> Pipeline | ExtraTreesClassifier:
    """Build the configured sklearn estimator without fitting or predicting.

    SVM experiments retain their notebook StandardScaler pipeline. Extra
    Trees experiments return the classifier directly without scaling.
    """

    config = (
        get_experiment_config(experiment)
        if isinstance(experiment, str)
        else experiment
    )
    if not isinstance(config, ExperimentConfig):
        raise TypeError("experiment must be an experiment ID or ExperimentConfig")

    parameters = dict(config.classifier_parameters)
    if config.classifier_type == "rbf_svm":
        classifier = SVC(**parameters)
        if config.pipeline_step_names is None:
            raise ValueError(f"{config.experiment_id} is missing its pipeline step names")
        scaler_name, classifier_name = config.pipeline_step_names
        return Pipeline(
            [
                (scaler_name, StandardScaler()),
                (classifier_name, classifier),
            ]
        )

    if config.classifier_type == "extra_trees":
        if config.preprocessing_requirements:
            raise ValueError(
                f"{config.experiment_id} unexpectedly requires preprocessing"
            )
        return ExtraTreesClassifier(**parameters)

    raise ValueError(f"Unsupported classifier type: {config.classifier_type!r}")
