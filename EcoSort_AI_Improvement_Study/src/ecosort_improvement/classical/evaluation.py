"""Metric utilities for caller-supplied classification labels and outputs."""

from collections.abc import Sequence
from typing import Any

import numpy as np
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    precision_recall_fscore_support,
)


def calculate_metrics(
    y_true: Sequence[str] | np.ndarray,
    y_pred: Sequence[str] | np.ndarray,
    class_order: Sequence[str],
) -> dict[str, Any]:
    """Calculate classification metrics without accessing models or files.

    ``class_order`` is mandatory and controls per-class report and confusion
    matrix ordering. Labels outside that order, empty inputs, non-1D inputs,
    and unequal input lengths are rejected. Undefined class metrics are zero,
    matching the notebook's ``zero_division=0`` convention.
    """

    if isinstance(class_order, (str, bytes)) or not isinstance(class_order, Sequence):
        raise TypeError("class_order must be a sequence of class-name strings")
    if not class_order or any(not isinstance(label, str) or not label for label in class_order):
        raise ValueError("class_order must contain non-empty class-name strings")
    if len(set(class_order)) != len(class_order):
        raise ValueError("class_order must not contain duplicate class names")

    true_array = np.asarray(y_true)
    pred_array = np.asarray(y_pred)
    if true_array.ndim != 1 or pred_array.ndim != 1:
        raise ValueError("y_true and y_pred must be one-dimensional")
    if true_array.size == 0 or pred_array.size == 0:
        raise ValueError("y_true and y_pred must not be empty")
    if true_array.size != pred_array.size:
        raise ValueError(
            f"y_true and y_pred lengths differ: {true_array.size} != {pred_array.size}"
        )

    true_labels = true_array.tolist()
    pred_labels = pred_array.tolist()
    expected_labels = set(class_order)
    observed_labels = set(true_labels) | set(pred_labels)
    unknown_labels = observed_labels - expected_labels
    if unknown_labels:
        raise ValueError(f"Labels are missing from class_order: {sorted(unknown_labels)!r}")

    precision, recall, f1, support = precision_recall_fscore_support(
        true_labels,
        pred_labels,
        labels=list(class_order),
        average=None,
        zero_division=0,
    )
    weighted_precision, weighted_recall, weighted_f1, _ = (
        precision_recall_fscore_support(
            true_labels,
            pred_labels,
            labels=list(class_order),
            average="weighted",
            zero_division=0,
        )
    )
    report = classification_report(
        true_labels,
        pred_labels,
        labels=list(class_order),
        target_names=list(class_order),
        output_dict=True,
        zero_division=0,
    )
    matrix = confusion_matrix(true_labels, pred_labels, labels=list(class_order))

    per_class = {
        label: {
            "precision": float(precision[index]),
            "recall": float(recall[index]),
            "f1": float(f1[index]),
            "support": int(support[index]),
        }
        for index, label in enumerate(class_order)
    }
    serializable_report: dict[str, Any] = {}
    for name, values in report.items():
        if isinstance(values, dict):
            serializable_report[name] = {
                metric: (int(value) if metric == "support" else float(value))
                for metric, value in values.items()
            }
        else:
            serializable_report[name] = float(values)

    return {
        "class_order": list(class_order),
        "n_samples": int(true_array.size),
        "accuracy": float(accuracy_score(true_labels, pred_labels)),
        "macro_precision": float(np.mean(precision)),
        "macro_recall": float(np.mean(recall)),
        "macro_f1": float(np.mean(f1)),
        "weighted_precision": float(weighted_precision),
        "weighted_recall": float(weighted_recall),
        "weighted_f1": float(weighted_f1),
        "per_class": per_class,
        "confusion_matrix": matrix.astype(int).tolist(),
        "classification_report": serializable_report,
    }
