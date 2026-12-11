"""Persist baseline result tables and comparison figures."""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd

METRICS = ["accuracy", "macro_precision", "macro_recall", "macro_f1", "weighted_f1"]


def write_outputs(results: pd.DataFrame, results_dir: Path, reports_dir: Path) -> None:
    results_dir, reports_dir = Path(results_dir), Path(reports_dir)
    results_dir.mkdir(parents=True, exist_ok=True)
    reports_dir.mkdir(parents=True, exist_ok=True)
    results.to_csv(results_dir / "baseline_results.csv", index=False)
    results.sort_values(["feature_set", "macro_f1_mean"], ascending=[True, False]).to_csv(
        results_dir / "comparison_by_feature.csv", index=False
    )
    results.pivot(index="model", columns="feature_set", values="macro_f1_mean").to_csv(
        results_dir / "macro_f1_by_feature.csv"
    )
    results.pivot(index="model", columns="feature_set", values="accuracy_mean").to_csv(
        results_dir / "accuracy_by_feature.csv"
    )
    for metric, title in (("macro_f1_mean", "Macro-F1 (3-fold CV)"), ("accuracy_mean", "Accuracy (3-fold CV)")):
        pivot = results.pivot(index="model", columns="feature_set", values=metric)
        axis = pivot.plot(kind="bar", figsize=(12, 6), ylim=(0, 1), rot=25)
        axis.set_ylabel(title)
        axis.set_title(f"EcoSort AI — baseline {title.lower()}")
        axis.legend(title="Feature set")
        axis.grid(axis="y", alpha=0.25)
        axis.figure.tight_layout()
        axis.figure.savefig(reports_dir / f"{metric.removesuffix('_mean')}_comparison.png", dpi=160)
        plt.close(axis.figure)


def write_report(results: pd.DataFrame, omissions: list[str], report_path: Path) -> None:
    best = results.sort_values("macro_f1_mean", ascending=False).head(10)
    report_columns = ["model", "feature_set", "macro_f1_mean", "macro_f1_std", "accuracy_mean",
                      "fit_time_mean_s", "evaluation_time_mean_s"]
    table = ["| " + " | ".join(report_columns) + " |", "| " + " | ".join(["---"] * len(report_columns)) + " |"]
    table.extend("| " + " | ".join(str(row[column]) for column in report_columns) + " |"
                 for _, row in best[report_columns].iterrows())
    lines = [
        "# Phase 3 — résultats des baselines",
        "",
        "Résultats réellement mesurés par validation croisée stratifiée à 3 plis sur la partition d'entraînement uniquement. "
        "Le jeu de test final n'a servi ni à la sélection ni à l'évaluation. Aucun réglage d'hyperparamètres n'a été réalisé.",
        "",
        "Macro-F1 est le critère de comparaison principal. Les temps sont les moyennes des trois plis et incluent respectivement "
        "le fit de pipeline et le score de validation; ils dépendent du matériel et de la charge de la machine.",
        "",
        "Les modèles linéaires et KNN utilisent StandardScaler à l'intérieur du pipeline, donc dans chaque pli d'entraînement. "
        "Les arbres ne sont pas mis à l'échelle et s'exécutent séquentiellement pour maîtriser la mémoire. Les modèles ont des "
        "paramètres de base fixes; les poids de classes, PCA et la recherche d'hyperparamètres sont réservés à la suite.",
        "Le modèle nommé Linear SVM est implémenté par SGDClassifier avec perte hinge (max_iter=1000, tol=1e-3), une formulation "
        "linéaire à marge. LinearSVC conventionnel n'a pas terminé un essai CV HOG dans un délai pratique; SGD hinge permet "
        "d'évaluer les quatre familles avec une implémentation constante. Il faut interpréter ce résultat comme une baseline SVM "
        "linéaire optimisée par descente stochastique.",
        "",
        "## Dix meilleures lignes selon le Macro-F1 moyen",
        "",
        *table,
        "",
        "## Expériences omises",
        "",
        *([f"- {item}" for item in omissions] or ["- Aucune expérience planifiée n'a été omise."]),
        "",
        "## Limites d'interprétation",
        "",
        "Ce sont des baselines à paramètres fixes, pas des modèles optimisés. La validation croisée estime les performances sur "
        "l'entraînement; elle ne remplace pas une évaluation finale indépendante. Aucun résultat test final n'est fourni dans cette étape.",
        "Les estimations de faisabilité KNN sont des micro-benchmarks et ne sont pas des scores prédictifs.",
    ]
    Path(report_path).write_text("\n".join(lines) + "\n", encoding="utf-8")
