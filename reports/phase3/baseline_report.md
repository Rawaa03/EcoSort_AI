# Phase 3 — résultats des baselines

Résultats réellement mesurés par validation croisée stratifiée à 3 plis sur la partition d'entraînement uniquement. Le jeu de test final n'a servi ni à la sélection ni à l'évaluation. Aucun réglage d'hyperparamètres n'a été réalisé.

Macro-F1 est le critère de comparaison principal. Les temps sont les moyennes des trois plis et incluent respectivement le fit de pipeline et le score de validation; ils dépendent du matériel et de la charge de la machine.

Les modèles linéaires et KNN utilisent StandardScaler à l'intérieur du pipeline, donc dans chaque pli d'entraînement. Les arbres ne sont pas mis à l'échelle et s'exécutent séquentiellement pour maîtriser la mémoire. Les modèles ont des paramètres de base fixes; les poids de classes, PCA et la recherche d'hyperparamètres sont réservés à la suite.
Le modèle nommé Linear SVM est implémenté par SGDClassifier avec perte hinge (max_iter=1000, tol=1e-3), une formulation linéaire à marge. LinearSVC conventionnel n'a pas terminé un essai CV HOG dans un délai pratique; SGD hinge permet d'évaluer les quatre familles avec une implémentation constante. Il faut interpréter ce résultat comme une baseline SVM linéaire optimisée par descente stochastique.

## Dix meilleures lignes selon le Macro-F1 moyen

| model | feature_set | macro_f1_mean | macro_f1_std | accuracy_mean | fit_time_mean_s | evaluation_time_mean_s |
| --- | --- | --- | --- | --- | --- | --- |
| Extra Trees | color | 0.708243256943354 | 0.011047671017042238 | 0.7106024730334123 | 0.32532310485839844 | 0.07984503110249837 |
| Random Forest | color | 0.6826290981965885 | 0.0115222445462909 | 0.6869244935543278 | 0.537101666132609 | 0.08245730400085449 |
| RBF SVM | color | 0.6384134088117365 | 0.007032982955166721 | 0.6482504604051565 | 0.32347289721171063 | 0.37969104448954266 |
| KNN | color | 0.6174192194733663 | 0.010465245369019735 | 0.6282557221783741 | 0.010988076527913412 | 0.054729064305623375 |
| Logistic Regression | color | 0.579278096690946 | 0.005038945157634633 | 0.590370955011839 | 0.34740503629048664 | 0.028287490208943684 |
| Random Forest | combined | 0.5369179847019077 | 0.009629512061379695 | 0.5701131281241779 | 16.038784662882488 | 0.07567079861958821 |
| Logistic Regression | combined | 0.5083070630800072 | 0.009499218422556056 | 0.5146014206787687 | 1.136731465657552 | 0.05104668935139974 |
| Linear SVM | color | 0.5047126985268079 | 0.011977021165716278 | 0.5074980268350434 | 0.34368308385213214 | 0.026087363560994465 |
| Linear SVM | combined | 0.49898212936847 | 0.007486055964973818 | 0.5040778742436202 | 26.11671543121338 | 0.041834354400634766 |
| Extra Trees | combined | 0.4925774264116442 | 0.0355760346238597 | 0.533806892922915 | 6.163530190785726 | 0.10230517387390137 |

## Expériences omises

- RBF SVM × HOG et Combined non tentés : calcul du noyau et stratégie multiclasses potentiellement coûteux à 3 800 échantillons et 4 356/4 426 dimensions; périmètre initial volontairement limité à Color/LBP.

## Limites d'interprétation

Ce sont des baselines à paramètres fixes, pas des modèles optimisés. La validation croisée estime les performances sur l'entraînement; elle ne remplace pas une évaluation finale indépendante. Aucun résultat test final n'est fourni dans cette étape.
Les estimations de faisabilité KNN sont des micro-benchmarks et ne sont pas des scores prédictifs.
