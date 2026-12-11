# Phase 4 — réglage des hyperparamètres

Tous les essais utilisent exclusivement des lignes du train Phase 3. Les index et valeurs du test tenu à part ne sont pas transmis au code de recherche, au score de sélection ou au refit. Il n'y a aucun score test dans ce rapport.

La sélection se fait avec Macro-F1. Les candidats baseline et Random Search d'un même groupe partagent le même jeu de développement et les mêmes plis StratifiedKFold à 3 partitions. Le score Phase 3 (validation sur le train complet) est affiché à titre de contexte; les comparaisons directes d'amélioration se font entre référence et Random Search Phase 4 sur le même sous-ensemble de développement.

## Modèle choisi sur la sélection interne

- Modèle : RBF SVM × color
- Paramètres : `{"classifier__C": 10.0, "classifier__class_weight": "balanced", "classifier__gamma": "scale"}`
- Macro-F1 de sélection interne : 0.7335515121887334
- Le pipeline retenu est réajusté sur les 3 801 lignes de train Phase 3. Il n'est pas évalué sur le test dans cette phase.

## Comparaison des groupes

| model | feature_set | phase3_full_train_cv_macro_f1 | phase4_default_dev_cv_macro_f1 | phase4_best_random_dev_cv_macro_f1 | phase4_selected_internal_macro_f1 | cv_fit_time_mean_s |
| --- | --- | --- | --- | --- | --- | --- |
| RBF SVM | color | 0.6384134088117365 | 0.6102709743584911 | 0.6977830100291715 | 0.7335515121887334 | 0.2784946759541829 |
| Extra Trees | color | 0.708243256943354 | 0.6777727272149289 | 0.7009727439485524 | 0.7298700796601875 | 1.0089765389760335 |
| Random Forest | color | 0.6826290981965885 | 0.662225184850964 | 0.6777745160603237 | 0.7225009298995109 | 3.0332436561584473 |
| KNN | color | 0.6174192194733663 | 0.5881167996365765 | 0.636629312601082 | 0.685015168271443 | 0.0052736666790830595 |
| Logistic Regression | color | 0.579278096690946 | 0.5737899501715163 | 0.5766356786429107 | 0.6165809912832191 | 0.2329701000029066 |
| Random Forest | combined | 0.5369179847019077 | 0.5248777589299193 | 0.5260447929447252 | 0.587936677817783 | 12.945492633337077 |
| Linear SVM | color | 0.5047126985268079 | 0.5028585739143357 | 0.5369664439778993 | 0.5398728726309676 | 0.1285958666606651 |
| Logistic Regression | combined | 0.5083070630800072 | 0.48983588841933146 | 0.5066539890241769 | 0.5184204634357208 | 2.5940029333384396 |
| Linear SVM | combined | 0.49898212936847 | 0.4726337610312683 | 0.4739764315617527 | 0.5103443636427433 | 19.62898756666497 |
| Extra Trees | lbp | 0.4454442626411208 | 0.4341597955222766 | 0.4406377553843634 | 0.4426976605424749 | 0.6298435333301313 |
| RBF SVM | lbp | 0.43349927213602224 | 0.42488181497063354 | 0.45657723386886984 | 0.4410634308016782 | 0.18775929999537766 |

## Limites et ressources

- Candidat omis pour coût : Random Forest × combined / random_004: max_features=0.5, n_estimators=150, max_depth=40, class_weight='balanced', min_samples_leaf=2; premier pli non terminé après plusieurs minutes, tandis que la référence RF × Combined prenait environ 16 s/pli.
- Convergence : Linear SVM (SGD hinge) × Combined a atteint max_iter pendant la sélection interne; ce résultat est conservé avec cet avertissement et n’est pas interprété comme preuve de convergence complète.

Le Macro-F1 de sélection interne sert à choisir la configuration et le groupe; ce score ne constitue pas une estimation finale indépendante. La sélection parmi plusieurs essais peut favoriser des configurations chanceuses. Le test final doit rester scellé jusqu'à une phase d'évaluation explicitement approuvée.
Les temps et paramètres de tous les candidats sont consignés dans `results/phase4/tuning_results.csv`. Le run est séquentiel et les checkpoints se trouvent sur D:. Les temps sont propres à cette machine et à sa charge pendant l'exécution.
