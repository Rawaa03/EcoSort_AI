# Phase 4.2 — protocole implémenté

## État actuel

L'implémentation et ses tests contractuels sont présents. **Aucune expérience n'a été lancée** : pas d'extraction de caractéristiques, de pilote HOG, d'ajustement, de validation croisée, de prédiction ni de sélection supplémentaire. Ce document décrit la méthode prévue; il ne contient aucun résultat mesuré.

## Données et vérification de l'alignement

La source est le split Phase 3 déjà sauvegardé : 3 801 indices d'entraînement et 951 indices réservés au test. Le code ouvre uniquement `train_idx`; il ne demande jamais la clé `test_idx`. Dans l'archive Phase 2, il demande uniquement `image_paths` et `y`, sans aucune clé `X_*`. NPZ décompresse chaque membre demandé intégralement; les deux membres de métadonnées sont donc temporairement décompressés en mémoire, puis le code sélectionne immédiatement les valeurs `train_idx`, supprime les tableaux complets et n'expose ni n'utilise les autres valeurs.

Les chemins sélectionnés sont comparés dans leur ordre exact avec les mêmes positions de `discover_labeled_images`, qui suit le tri déterministe Phase 2. Les étiquettes sont comparées aux classes déduites des chemins train. Sont vérifiés : nombre de lignes, indices distincts et dans les limites, chemins distincts, classes autorisées, égalité exacte chemin/étiquette. Ce contrôle ne lit que les entrées de répertoire; aucun pixel n'est ouvert. Toute différence arrête l'exécution avant le premier appel à `preprocess_image`.

## Registre des candidats

| Groupe | Modèle et caractéristiques | Candidats principaux | Référence | Total |
|---|---|---:|---|---:|
| 42-A | RBF SVM, Color+LBP; `C={1,10,100}`, `gamma={scale,0.01,0.1}`, poids `{None,balanced}` | 18 | A-R1 : SVM Color, C=10, gamma=scale, poids balanced | 19 |
| 42-B | KNN, Color+LBP; voisins `{5,11,21}`, poids `{uniform,distance}`, Minkowski `p={1,2}` | 12 | B-R1 : Color, k=3, distance, p=2 | 13 |
| 42-C | Extra Trees, Color+LBP; `max_features={sqrt,0.5}`, poids `{None,balanced}`; 100 arbres, profondeur 40, feuille 1 | 4 | C-R1 : Color, 100 arbres, profondeur 40, max_features=.5, balanced | 5 |
| 42-D | Logistic Regression `C=1` et SGD hinge `alpha=.001`, Combined, `k={256,512,1024,all}`, balanced | 8 | — | 8 |
| 42-E | SGD hinge, Color+HOG, `k={256,512,1024,all}`, `alpha={.0001,.001}`, balanced | 8 | E-R1 : SGD Color, alpha=.001, balanced | 9 |
| **Total** |  | **50** | **4 références** | **54** |

Les paramètres sont déclarés dans `src/experiments/phase42_config.py` et gelés dans des dataclasses immuables. La grille ne dépend d'aucun résultat observé. En cas de pilote HOG non concluant, retirer le groupe 42-E et E-R1 : 42-A à 42-D totalisent alors 45 candidats.

## Pipelines et choix

- `StandardScaler` est ajusté dans chaque pli pour RBF SVM, KNN, Logistic Regression et SGD hinge. Extra Trees n'est pas standardisé.
- Les groupes 42-D et 42-E placent `SelectKBest(f_classif)` à l'intérieur du pipeline. La sélection est donc réajustée dans le seul sous-ensemble d'entraînement de chaque pli. `k="all"` est un contrôle passant toutes les colonnes sans calcul de sélection.
- Tous les estimateurs utilisent un seul processus et une limite de threads BLAS à 1.
- Macro-F1 est le critère principal; Accuracy, Macro Precision, Macro Recall, Weighted F1, mesures par classe, support, temps de fit et temps de prédiction sont aussi prévus.

## Validation imbriquée et sélection

Trois plis externes stratifiés, mélangés, graine 42, estiment la procédure de choix. Pour chaque pli externe, trois plis internes stratifiés sont construits uniquement sur son sous-ensemble d'entraînement. Les mêmes index internes sont réutilisés par chaque candidat au sein de ce pli externe. Chaque candidat est comparé par Macro-F1 sur ces trois mêmes plis.

La sélection est pré-déclarée en deux niveaux, tous deux limités aux trois plis internes du pli externe courant : (1) dans chacun des cinq groupes, la règle one-SE retient un finaliste parmi les candidats du groupe; (2) la règle one-SE compare directement les cinq finalistes, avec leurs scores sur les mêmes trois plis internes, pour désigner le gagnant global de ce pli externe. Si HOG est omis, quatre finalistes sont comparés. Aucun score des neuf plis internes provenant de plis externes différents n'est regroupé pour produire une sélection globale. Les résultats externes par groupe sont descriptifs et ne servent pas à choisir le gagnant global.

Pour chaque appel one-SE, le meilleur Macro-F1 moyen est d'abord trouvé. En cas d'égalité exacte, l'ancre de calcul est le candidat le plus simple selon la règle ci-dessous. L'erreur standard est l'écart-type d'échantillon (`ddof=1`) des trois scores Macro-F1 de cette ancre, divisé par `sqrt(3)`. Sont admissibles les candidats dont la moyenne est au moins `meilleure moyenne − SE`; l'ordre de simplicité départage ensuite. C'est l'heuristique conventionnelle one-SE sur les plis partagés, pas un intervalle de confiance : trois plis donnent une estimation incertaine et les plis ne sont pas revendiqués comme observations indépendantes.

Le gagnant global est choisi **avant** tout fit externe. Les cinq finalistes sont ensuite ajustés sur tout l'entraînement externe et évalués sur le pli externe; le modèle global choisi est réutilisé parmi ces cinq fits. Cela conserve le budget de 15 réajustements. Ses prédictions forment une OOF par indice original train, soit 3 801 lignes. La procédure peut choisir des candidats différents dans les trois plis; les métriques OOF regroupées décrivent cette procédure, pas un pipeline unique gelé. Aucun choix final inter-pli n'est fait à partir des scores externes ou de neuf scores internes agrégés. Le jeu test n'est jamais chargé.

### Règle pratique de simplicité, fixée avant les résultats

Cette règle sert uniquement à départager les candidats admissibles one-SE; elle ne prétend pas mesurer une complexité universelle entre familles. L'ordre de tri est : moins de caractéristiques retenues d'abord (pour `all`, utiliser la dimension d'entrée); puis priorité fixe de famille SGD hinge, Logistic Regression, KNN, RBF SVM, Extra Trees; enfin paramètres propres à la famille et identifiant stable.

- SGD : `alpha` plus élevé avant plus faible, car il impose une régularisation plus forte.
- Logistic Regression et RBF SVM : `C` plus faible avant plus élevé, car il régularise plus fortement. Pour RBF, `gamma="scale"` est placé avant les valeurs numériques, puis gamma numérique croissant. C'est une convention stable; `scale` dépend des données du pli et gamma n'est pas une mesure universelle de complexité.
- KNN : davantage de voisins avant moins, `uniform` avant `distance`, et `p=2` avant `p=1`. Le nombre de voisins représente un lissage plus large; le reste est une préférence pratique fixe, pas une comparaison de coût de calcul.
- Extra Trees : profondeur plus faible, fraction de variables candidates plus petite (`sqrt` avant 0,5 pour ces dimensions), moins d'arbres et davantage d'observations par feuille sont préférés. Les poids de classes ne sont pas classés comme complexité; l'identifiant stable termine l'ordre.
- À paramètres égaux, moins de colonnes retenues gagne; `k="all"` utilise la dimension complète. L'ordre de famille est seulement une priorité opérationnelle reproductible entre modèles différents.

## Comptage exact des ajustements

- HOG admissible : 486 fits internes + 15 réajustements externes = **501 fits du budget CV**.
- HOG exclu : 405 fits internes + 12 réajustements externes = **417 fits du budget CV**.
- Le pilote HOG est comptabilisé séparément : s'il démarre et appelle `fit`, cela ajoute un appel de fit tenté. Pilote réussi : 501 CV + 1 pilote = **502**. Pilote terminé avec échec du seuil projeté après le fit : 417 CV + 1 pilote = **418**. HOG omis avant le fit pilote (précontrôle ou worker arrêté avant `fit_started`) : **417**. Le champ `pilot_fit_started` permet de déterminer le total réel; un fit interrompu après démarrage est compté comme une tentative.
- Le choix global externe réutilise les modèles de groupe; aucun fit global supplémentaire n'est ajouté.

## Politique du pilote HOG (code seulement; non exécuté)

Le pilote utilise au plus les 500 premiers exemples train, Color+HOG, SGD hinge à `alpha=.0001`, `class_weight=balanced`, sans réduction (`k=all`). L'extraction et le fit se déroulent dans un worker séparé supervisé par le parent. Le watchdog peut terminer puis joindre le worker à une échéance murale stricte de 15 minutes au total, extraction comprise. Le parent surveille la RAM système et le RSS du worker; il arrête le worker sous 1,5 Go de RAM disponible, à RSS ≥1,8 Go, si C: <2 Go libres ou D: <5 Go, ou si les sorties/cache Phase 4.2 dépassent 500 Mo. Au départ, il faut ≥3 Go de RAM disponible. Le fit projeté est `temps de fit observé × (2534/500) × 2`; projection >60 secondes = omission.

Les échecs récupérables du pilote (erreur d'un contrôle disque/mémoire/espace, seuil de ressource, timeout, exception ou code de sortie non nul du worker, extraction/fit pilote en erreur) produisent un statut `omitted` avec une raison explicite. Le code enregistre séparément worker démarré, fit démarré et fit terminé; un fit interrompu après démarrage compte comme tentative, mais pas comme terminé. Après l'arrêt du worker, le parent confirme qu'il est terminé et re-vérifie disque, RAM disponible (≥1,5 Go) et budget de stockage avant de poursuivre sans HOG. Si le nettoyage, la télémétrie ou cette vérification ne peut être confirmé, le runner s'arrête au lieu de poursuivre. L'omission retire automatiquement 42-E et E-R1.

## Stockage et artefacts

Le wrapper `scripts/run_phase42.ps1` vérifie C:/D: et dirige `TEMP`, `TMP`, `JOBLIB_TEMP_FOLDER`, le cache bytecode, Matplotlib et les threads vers D:. Il exige `-Execute` pour démarrer le runner. Toute sortie future est confinée à `results/phase4_2/` et `reports/phase4_2/`; le runner refuse les sorties déjà présentes. Les répertoires Phase 1–5 ne sont pas des destinations d'écriture. Le manifeste `results/phase4_2/phase42_artifact_baseline.json` conserve les SHA-256 des artefacts Phase 1–4 ciblés et seulement les métadonnées fichier (chemin, taille, date de modification) de Phase 5, sans lire le contenu de ses prédictions, métriques ou figures. Les métadonnées futures incluent la version du protocole, la graine, OS, Python, versions NumPy/scikit-learn/SciPy/Pillow, processeur, cœurs logiques, RAM installée, limites de threads configurées et statut/raison du pilote. Les champs non disponibles sont enregistrés comme `null` ou indiqués comme indisponibles dans le rapport.

## Architecture du code

- `src/experiments/phase42_config.py` : registre des candidats, pipelines, règle one-SE, budget et constantes des garde-fous.
- `src/experiments/train_only_features.py` : indices train, validation du catalogue/chemins/étiquettes et extraction des seules familles demandées, une à la fois.
- `src/experiments/phase42_runner.py` : contrôles ressources, pilote défini, plis imbriqués, évaluation, sélection, OOF et sorties Phase 4.2. Il ne s'exécute pas à l'import.
- `scripts/run_phase42.ps1` : lanceur PowerShell avec vérification disque, caches D: et confirmation `-Execute`.
- `tests/test_phase42.py` : tests contractuels mockés, worker simulé et métriques synthétiques, sans lecture d'image, extraction réelle, fit de modèle, CV ni prédiction.

## Validation d'implémentation

Commande ciblée (PowerShell, racine du dépôt) :

```powershell
$env:TEMP = (Join-Path (Get-Location) 'results\phase4_2\tmp')
$env:TMP = $env:TEMP
$env:PYTHONPYCACHEPREFIX = (Join-Path (Get-Location) 'results\phase4_2\pycache')
.\.venv\Scripts\python.exe -B -m unittest discover -s tests -p test_phase42.py -v
```

La commande d'expérience, réservée à une approbation future, sera `.\scripts\run_phase42.ps1 -Execute`. Ne pas lancer cette commande dans le cadre de la validation d'implémentation.
