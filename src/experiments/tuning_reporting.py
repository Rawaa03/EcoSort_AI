"""Phase 4 result tables, plots, and explanatory report."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
RESULTS_DIR = ROOT / "results" / "phase4"
REPORTS_DIR = ROOT / "reports" / "phase4"


def write_phase4_reports(
    checkpoint: pd.DataFrame,
    selections: pd.DataFrame,
    results_dir: Path = RESULTS_DIR,
    reports_dir: Path = REPORTS_DIR,
    phase3_results: Path = ROOT / "results" / "phase3" / "baseline_results.csv",
    omitted_candidates: list[dict[str, object]] | None = None,
    convergence_notes: list[str] | None = None,
) -> None:
    results_dir, reports_dir = Path(results_dir), Path(reports_dir)
    results_dir.mkdir(parents=True, exist_ok=True)
    reports_dir.mkdir(parents=True, exist_ok=True)
    checkpoint.to_csv(results_dir / "tuning_results.csv", index=False)
    references = checkpoint[checkpoint["candidate_role"] == "Phase 3 default"].copy()
    references.to_csv(results_dir / "default_references.csv", index=False)
    comparisons = []
    phase3 = pd.read_csv(phase3_results)
    selection_lookup = selections.set_index("group_key").to_dict("index")
    for group_key, group_rows in checkpoint.groupby("group_key"):
        candidates = group_rows[group_rows["candidate_role"] == "random_search"]
        best_random = candidates.sort_values("macro_f1_mean", ascending=False).head(1)
        ref = group_rows[group_rows["candidate_role"] == "Phase 3 default"].head(1)
        if best_random.empty or ref.empty:
            continue
        random_row, ref_row = best_random.iloc[0], ref.iloc[0]
        selection_row = selection_lookup.get(group_key, {})
        old = phase3[(phase3["model"] == random_row["model"]) &
                     (phase3["feature_set"] == random_row["feature_set"])]
        old_score = float(old.iloc[0]["macro_f1_mean"]) if not old.empty else float("nan")
        comparisons.append({
            "group_key": group_key, "model": random_row["model"], "feature_set": random_row["feature_set"],
            "phase3_full_train_cv_macro_f1": old_score,
            "phase4_default_dev_cv_macro_f1": float(ref_row["macro_f1_mean"]),
            "phase4_best_random_dev_cv_macro_f1": float(random_row["macro_f1_mean"]),
            "phase4_selected_dev_cv_macro_f1": float(selection_row.get("cv_macro_f1_mean", float("nan"))),
            "phase4_selected_internal_macro_f1": float(selection_row.get("selection_macro_f1", float("nan"))),
            "selected_candidate_id": selection_row.get("candidate_id", ""),
            "selected_params_json": selection_row.get("params_json", "{}"),
            "best_random_params_json": random_row["params_json"],
            "cv_fit_time_mean_s": float(random_row["fit_time_mean_s"]),
        })
    comparison = pd.DataFrame(comparisons)
    comparison.to_csv(results_dir / "tuning_comparison.csv", index=False)

    if not comparison.empty:
        indexed = comparison.set_index("group_key")
        ax = indexed[["phase4_default_dev_cv_macro_f1", "phase4_best_random_dev_cv_macro_f1"]].plot(
            kind="bar", figsize=(13, 6), ylim=(0, 1), rot=35
        )
        ax.set_ylabel("Macro-F1 moyen (CV 3 plis, développement uniquement)")
        ax.set_title("EcoSort AI — référence Phase 3 vs settings Random Search Phase 4")
        ax.legend(["Réglage baseline", "Meilleur réglage échantillonné"])
        ax.grid(axis="y", alpha=0.25)
        ax.figure.tight_layout()
        ax.figure.savefig(reports_dir / "macro_f1_default_vs_tuned_cv.png", dpi=160)
        plt.close(ax.figure)

        selection_plot = selections.sort_values("selection_macro_f1", ascending=False).set_index("group_key")
        ax = selection_plot["selection_macro_f1"].plot(kind="bar", figsize=(13, 6), ylim=(0, 1), rot=35)
        ax.set_ylabel("Macro-F1 (partition interne de sélection)")
        ax.set_title("EcoSort AI — comparaison des finalistes sans utiliser le test")
        ax.grid(axis="y", alpha=0.25)
        ax.figure.tight_layout()
        ax.figure.savefig(reports_dir / "internal_selection_macro_f1.png", dpi=160)
        plt.close(ax.figure)

    winner_path = results_dir / "selected_model.json"
    winner = json.loads(winner_path.read_text(encoding="utf-8")) if winner_path.exists() else {}
    best_rows = comparison.sort_values("phase4_selected_internal_macro_f1", ascending=False).head(11)
    table_cols = ["model", "feature_set", "phase3_full_train_cv_macro_f1", "phase4_default_dev_cv_macro_f1",
                  "phase4_best_random_dev_cv_macro_f1", "phase4_selected_internal_macro_f1",
                  "cv_fit_time_mean_s"]
    md = ["| " + " | ".join(table_cols) + " |", "| " + " | ".join(["---"] * len(table_cols)) + " |"]
    md.extend("| " + " | ".join(str(row[col]) for col in table_cols) + " |"
              for _, row in best_rows[table_cols].iterrows())
    report = [
        "# Phase 4 — réglage des hyperparamètres",
        "",
        "Tous les essais utilisent exclusivement des lignes du train Phase 3. Les index et valeurs du test tenu à part ne sont "
        "pas transmis au code de recherche, au score de sélection ou au refit. Il n'y a aucun score test dans ce rapport.",
        "",
        "La sélection se fait avec Macro-F1. Les candidats baseline et Random Search d'un même groupe partagent le même jeu de "
        "développement et les mêmes plis StratifiedKFold à 3 partitions. Le score Phase 3 (validation sur le train complet) est "
        "affiché à titre de contexte; les comparaisons directes d'amélioration se font entre référence et Random Search Phase 4 "
        "sur le même sous-ensemble de développement.",
        "",
        "## Modèle choisi sur la sélection interne",
        "",
        f"- Modèle : {winner.get('selected_model', 'non disponible')} × {winner.get('feature_set', 'non disponible')}",
        f"- Paramètres : `{json.dumps(winner.get('params', {}), sort_keys=True)}`",
        f"- Macro-F1 de sélection interne : {winner.get('internal_selection_macro_f1', 'non disponible')}",
        "- Le pipeline retenu est réajusté sur les 3 801 lignes de train Phase 3. Il n'est pas évalué sur le test dans cette phase.",
        "",
        "## Comparaison des groupes",
        "",
        *md,
        "",
        "## Limites et ressources",
        "",
        *([f"- Candidat omis pour coût : {item['model']} × {item['feature_set']} / {item['candidate_id']}: {item['reason']}"
           for item in (omitted_candidates or [])] or ["- Aucun candidat n'a été omis pour coût."]),
        *([f"- Convergence : {note}" for note in (convergence_notes or [])] or
          ["- Aucun avertissement de convergence n'a été enregistré pendant le run surveillé."]),
        "",
        "Le Macro-F1 de sélection interne sert à choisir la configuration et le groupe; ce score ne constitue pas une estimation "
        "finale indépendante. La sélection parmi plusieurs essais peut favoriser des configurations chanceuses. Le test final doit "
        "rester scellé jusqu'à une phase d'évaluation explicitement approuvée.",
        "Les temps et paramètres de tous les candidats sont consignés dans `results/phase4/tuning_results.csv`. Le run est séquentiel "
        "et les checkpoints se trouvent sur D:. Les temps sont propres à cette machine et à sa charge pendant l'exécution.",
    ]
    (reports_dir / "phase4_tuning_report.md").write_text("\n".join(report) + "\n", encoding="utf-8")
