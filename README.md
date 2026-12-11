# EcoSort AI

Traditional machine learning for waste classification using handcrafted image features.

EcoSort AI est un projet académique individuel consacré à la classification de neuf catégories de déchets à partir du jeu RealWaste. Le parcours principal étudie des descripteurs conçus manuellement (couleur, LBP et HOG) avec des classifieurs supervisés classiques. Une étude d’amélioration séparée explore aussi des réseaux profonds; ses scores proviennent d’un nouveau split de validation et ne sont pas directement comparables aux résultats des phases officielles.

L’Improvement Study rapporte sur sa validation EfficientNetB0 fine-tuné à 83,31 % d’accuracy et 83,44 % de Macro-F1. L’expérience E3 (Color + LBP + RBF SVM) rapporte 77,53 % d’accuracy et 77,96 % de Macro-F1 sur son protocole de validation. Ces résultats sont présentés séparément et ne remplacent pas les phases officielles.

## Contenu du dépôt public

Le dépôt contient le code, la documentation et les résultats tabulaires/figures retenus. Les datasets, matrices de caractéristiques, modèles entraînés, checkpoints, fichiers de prédictions et artefacts du test final sont exclus par `.gitignore`. Pour reproduire les expériences qui nécessitent des données ou modèles, suivre leurs instructions de téléchargement et d’attribution; ne pas ajouter les fichiers ignorés au dépôt.

## Phase 1: dataset setup and inspection

The project uses RealWaste from UCI. The UCI ZIP is also mirrored on Hugging Face as individual image files. The mirror's published metadata matches UCI's 4,752 images, nine classes, class counts, 524×524 resolution, and CC BY 4.0 license; it is a third-party mirror, so we treat this as metadata-matched rather than byte-for-byte verified.

Clone the mirror from the project root in PowerShell (Git LFS is needed for the image files):

```powershell
git lfs install
git clone --depth 1 https://huggingface.co/datasets/shahzaibvohra/realwaste data/raw/realwaste-hf
```

If a transfer is interrupted after cloning has begun, continue fetching the remaining image files with:

```powershell
git -C data/raw/realwaste-hf lfs pull
```

Then create the environment and run the inspection script:

```powershell
py -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python src\inspect_dataset.py
```

The script reads either the Hugging Face image folder or a complete UCI ZIP. It checks the file count, class counts, image readability and dimensions, unexpected paths, and exact duplicates. The current mirror contains one extra unlabeled JPEG named `readme.md`; the script flags it as unexpected and excludes it from labeled class totals. It writes `reports/class_distribution.csv`, `reports/class_distribution.png`, and `reports/sample_grid.png`.

## Phase 2 — prétraitement et caractéristiques faites à la main

La Phase 2 est terminée. Les images sont corrigées selon EXIF, converties en RGB et redimensionnées à 96 × 96 avec Pillow/LANCZOS. Les caractéristiques sont calculées sur des représentations RGB/HSV normalisées et en niveaux de gris :

- Couleur : histogrammes RGB et HSV, 8 bins par canal normalisés par pixel, plus moyenne et écart-type par canal (60 valeurs).
- Texture : histogramme LBP `uniform`, `P=8`, `R=1`, normalisé (10 valeurs).
- Contours/forme : HOG, 9 orientations, cellules 8 × 8, blocs 2 × 2, normalisation `L2-Hys` (4 356 valeurs).
- Combiné : couleur + LBP + HOG, dans cet ordre (4 426 valeurs).

Une ligne des matrices représente une image; `y` contient son étiquette et `image_paths` son chemin relatif. Les fichiers sont stockés en `float32` dans un fichier NumPy compressé et sont accompagnés d'un manifeste décrivant les colonnes et paramètres. Aucun classifieur n'a été entraîné.

### Vérifications et commandes PowerShell

Depuis la racine du dépôt :

```powershell
.\.venv\Scripts\Activate.ps1
python -m unittest discover -s tests -v
python -m src.feature_smoke --images-per-class 1
python -m src.visualize_features --sample-count 3
python -m src.build_feature_dataset --limit 9
python -m src.build_feature_dataset --all
```

Le smoke test traite une image par classe. Le constructeur de matrices traite 9 images par défaut pour un essai; `--all` est requis pour traiter les 4 752 images. Pour régénérer les sorties existantes, ajouter explicitement `--overwrite`.

Sorties validées :

- `data/processed/feature_matrices.npz` : matrices `X_color`, `X_lbp`, `X_hog`, `X_combined`, étiquettes `y` et chemins `image_paths`.
- `data/processed/feature_manifest.json` : noms de colonnes, dimensions, paramètres et comptages par classe.
- `reports/feature_diagnostics.png` : exemples d'images et visualisations histogrammes/LBP/HOG.
- `data/processed/feature_matrices_sample.npz` et `feature_manifest_sample.json` : essai de 9 images, une par classe.

L'interpréteur actif sur le poste est Python 3.15. `requirements.txt` épingle scikit-image 0.27.0rc1, préversion qui fournit une roue Windows CPython 3.15. Revoir cette dépendance lorsqu'une version stable compatible est disponible ou si l'interpréteur change.

## Dataset citation

Single, S., Iranmanesh, S., & Raad, R. (2023). *RealWaste* [Dataset]. UCI Machine Learning Repository. https://doi.org/10.24432/C5SS4G. Licensed CC BY 4.0; retain attribution when redistributing adapted material. Hugging Face mirror: https://huggingface.co/datasets/shahzaibvohra/realwaste.

## Phase 3 — baselines supervisées

Les baselines ont été évaluées sur les matrices Phase 2 existantes sans les régénérer. Le split stratifié 80/20 (graine 42) est enregistré dans `results/phase3/split_indices.npz`; la validation croisée à 3 plis utilise uniquement les 3 801 observations d'entraînement. Les 951 observations du test final ne sont pas utilisées pour choisir ou scorer les modèles dans cette étape.

Les six modèles comparés sont Logistic Regression, Linear SVM à perte hinge optimisée par SGD, RBF SVM, Random Forest, Extra Trees et KNN. Les quatre familles Color, LBP, HOG et Combined ont été évaluées, sauf RBF SVM avec HOG/Combined (non tenté en raison du coût potentiel des noyaux multiclasses de haute dimension). KNN a été testé sur les quatre familles après un micro-benchmark de faisabilité. Les mises à l'échelle sont ajustées dans les pipelines au sein de chaque pli; les modèles d'arbres ne sont pas mis à l'échelle.

Le Macro-F1 moyen de validation croisée est le critère principal. La baseline mesurée la plus élevée est Extra Trees × Color, Macro-F1 = 0,7082 et accuracy = 0,7106. Ce résultat n'est pas le score du test final et aucun modèle final n'est sélectionné. Le Linear SVM utilise `SGDClassifier(loss="hinge", max_iter=1000, tol=1e-3)` : `LinearSVC` ne terminait pas une CV sur HOG dans un délai pratique; l'optimiseur SGD à perte hinge a été retenu pour comparer une formulation linéaire à marge sur toutes les familles. Les arbres utilisent `n_jobs=1` après une erreur mémoire observée avec le parallélisme sur Extra Trees × HOG.

Artefacts : `results/phase3/baseline_results.csv` (mesures et temps par combinaison), `comparison_by_feature.csv`, `macro_f1_by_feature.csv`, `accuracy_by_feature.csv`, split et métadonnées dans `results/phase3/`; graphiques et analyse dans `reports/phase3/`.

Depuis PowerShell, à la racine du projet :

```powershell
.\.venv\Scripts\python.exe -m src.experiments.runner
```

Le runner refuse d'écraser les artefacts finaux existants. Ajouter `--overwrite` pour les remplacer et relancer les baselines.

## Phase 4 — réglage des hyperparamètres

Le réglage utilise seulement les 3 801 observations d'entraînement du split Phase 3. Les modèles sont comparés avec des plis CV partagés à 3 partitions; le test final de 951 images n'a pas été chargé ni évalué. Les fichiers Phase 3 sont préservés et les 13 empreintes SHA-256 ont été vérifiées après le run.

Le plan comprenait 11 références Phase 3 et jusqu'à 56 configurations aléatoires. 55 configurations aléatoires ont terminé (66 configurations au total, 198 ajustements CV). Un candidat Random Forest × Combined très coûteux a été omis après plusieurs minutes sans terminer son premier pli. RBF SVM × Color a obtenu le meilleur Macro-F1 de sélection interne : 0,7336 (`C=10`, `gamma=scale`, poids équilibrés). Cette valeur sert uniquement à choisir le modèle; ce n'est pas une estimation finale indépendante. Le pipeline choisi est enregistré dans `results/phase4/best_tuned_pipeline.joblib` et ajusté sur le train Phase 3 complet.

Le Linear SVM × Combined, implémenté avec SGD à perte hinge, a signalé l'atteinte de `max_iter` pendant la sélection interne. Son score doit être interprété avec cette réserve.

Les tableaux, configurations, checkpoints, partition interne et métadonnées se trouvent dans `results/phase4/`; le rapport et les graphiques sont dans `reports/phase4/`. L'exécution séquentielle redirige les fichiers temporaires et caches vers D:. Vérification des tests et smoke synthétique :

```powershell
.\scripts\run_phase4.ps1 -Tests
.\scripts\run_phase4.ps1 -Smoke
```

Pour relancer toute la recherche (opération coûteuse), utiliser `./scripts/run_phase4.ps1` depuis la racine du dépôt. Aucun score du test final n'a été calculé.

## Phase 5 — évaluation finale sur le test tenu à part

Le pipeline gelé de Phase 4 a été contrôlé (SHA-256 `fc781b3a848755d5f58c722d3b9dce39270729ac3e841a08f86d439e903b50c1`) puis évalué **une seule fois** sur les 951 indices de test du split stratifié Phase 3 (graine 42). Le pipeline est `StandardScaler` + SVC RBF sur Color (60 caractéristiques), avec `C=10`, `gamma=scale` et `class_weight=balanced`; il a été ajusté sur les 3 801 observations train. Aucun réentraînement, réglage ou choix de modèle n'a été fait à partir du test.

| Mesure test | Score |
| --- | ---: |
| Accuracy | 0,7592 |
| Macro Precision | 0,7565 |
| Macro Recall | 0,7682 |
| Macro-F1 | 0,7609 |
| Weighted F1 | 0,7579 |

Les meilleurs rappels par classe sont Vegetation (0,9080) et Food Organics (0,9024); les plus faibles sont Miscellaneous Trash (0,5960), Textile Trash (0,6875) et Plastic (0,6973). La confusion la plus fréquente est Plastic → Glass (13 images), suivie de Metal → Plastic et Plastic → Miscellaneous Trash (12 chacune). Les CSV fournissent le détail complet par classe et les matrices de confusion brutes et normalisées.

Le score Phase 5 est une mesure finale sur le test tenu à part. Il ne se compare pas directement au meilleur Macro-F1 CV de Phase 3 (0,7082, Extra Trees × Color) ni au 0,7336 de la partition interne de sélection Phase 4, qui utilisent d'autres protocoles. Le jeu test ne doit plus être utilisé pour ajuster ce modèle.

Les résultats, prédictions sauvegardées immédiatement après leur génération, métadonnées et contrôles d'intégrité sont dans `results/phase5/`. Le rapport détaillé et les trois figures sont dans `reports/phase5/`. Le temps mesuré est de 0,280 s pour prédire les 951 images sur le poste Windows utilisé (mesure dépendante de la machine). Les empreintes de 37 artefacts durables Phase 2/3/4 ont été vérifiées sans écart.

Commandes de reproductibilité des validations (le mode évaluation est volontairement à usage unique et refuse d'écraser ses sorties) :

```powershell
.\scripts\run_phase5.ps1 -Smoke
.\scripts\run_phase5.ps1 -Tests
.\scripts\run_phase5.ps1 -Evaluate
```

## External image prediction observations — 2026-11-30

Six user-supplied images were explored with the frozen Phase 5 pipeline through `scripts/predict_image.py`. These are qualitative external observations, not a new benchmark and not part of RealWaste. The model was not trained, refitted, tuned, or changed. The Phase 5 test metrics above remain the official held-out evaluation and were not recalculated from these examples.

The selected artifact is `results/phase4/best_tuned_pipeline.joblib` (SHA-256 `fc781b3a848755d5f58c722d3b9dce39270729ac3e841a08f86d439e903b50c1`). It expects the 60 Color features (RGB/HSV histograms and statistics). The prediction script uses the shared EXIF/RGB/96×96 preprocessing and validates the artifact before predicting.

| Example | Expected label supplied | Prediction | Observation |
| --- | --- | --- | --- |
| Transparent bottle, natural background | Plastic | Textile Trash | Incorrect for the supplied label |
| Same physical bottle, white background | Plastic | Miscellaneous Trash | Incorrect; prediction differs from the natural-background view |
| Same bottle, tighter framing | Plastic | Miscellaneous Trash | Incorrect for the supplied label |
| Opaque plastic container | Plastic | Miscellaneous Trash | Incorrect for the supplied label |
| Plastic bag | Plastic | Miscellaneous Trash | Incorrect for the supplied label |
| Cardboard piece | Cardboard* | Miscellaneous Trash | Incorrect if the provisional label is correct |

\* The cardboard label was inferred from the filename and was not independently verified. The first three photographs show the same physical bottle and therefore are not three independent objects. Five of the six predictions are Miscellaneous Trash, but this tiny, deliberately selected sample cannot estimate accuracy or establish class bias. Background sensitivity, framing, domain shift, and the limited information in global color features are possible explanations to investigate, not conclusions established by these observations.

Run one image from the project root in PowerShell (replace the example path):

```powershell
.\.venv\Scripts\python.exe .\scripts\predict_image.py ".\data\external_test\IMAGE.jpg"
```

Keep external images in a separate folder such as `data/external_test/`; do not add them to RealWaste, the Phase 2 feature matrices, or any historical split. A useful future external study would need independently sourced and verified labels, multiple distinct objects per class, and coverage of all nine categories. Do not adjust the frozen model from these six examples. The observations and limitations are recorded in `reports/external_testing/external_prediction_observations_2026-11-30.md`.

## Phases du projet

1. Inspection et exploration du dataset — terminée.
2. Prétraitement et caractéristiques faites à la main — terminée.
3. Baselines CV — terminées.
4. Réglage des hyperparamètres sur les seules données d'entraînement — terminé.
4.2. Expériences complémentaires contrôlées — code et tests implémentés; aucune expérience, extraction de caractéristiques, validation croisée, prédiction ou sélection de modèle n'a encore été exécutée. Attendre une approbation explicite après revue de l'implémentation.
5. Évaluation finale unique sur le test tenu à part — terminée; ne pas réutiliser ce test pour optimiser le modèle.
6. Application Streamlit et rapports de performance — non commencée; envisagée après revue des expériences Phase 4.2, afficher les performances réelles sans réentraîner implicitement le modèle.

### Phase 4.2 — protocole implémenté, expériences en attente

Cette extension de recherche utilise uniquement les 3 801 lignes d'entraînement sauvegardées par la Phase 3. Le lecteur demande exclusivement les membres `image_paths` et `y` du NPZ Phase 2; comme ces membres sont compressés séparément, NumPy les décompresse au complet, puis le code conserve uniquement les entrées `train_idx`. Aucun membre `X_*`, indice `test_idx`, image de test ou résultat Phase 5 ne doit être lu. Les chemins et étiquettes train sont comparés à l'ordre déterministe du catalogue avant toute ouverture d'image.

Le registre contient 54 candidats explicites, références incluses : 42-A RBF SVM Color+LBP (18 + 1 référence), 42-B KNN Color+LBP (12 + 1), 42-C Extra Trees Color+LBP (4 + 1), 42-D sélection de variables sur Combined (8), et 42-E SGD hinge Color+HOG (8 + 1). Si le pilote HOG échoue, 42-E et sa référence sont omis, donnant 45 candidats et quatre groupes.

Le protocole prévu est une validation imbriquée stratifiée 3×3, graine 42 pour les plis externes et plis internes déterministes partagés entre candidats dans chaque pli externe. Pour chaque pli externe, chaque groupe sélectionne un finaliste avec ses trois scores internes; une sélection globale compare ensuite les cinq finalistes sur ces mêmes trois plis. La règle 1-SE utilise l'écart-type d'échantillon des trois scores du meilleur candidat (divisé par `sqrt(3)`), puis un ordre de simplicité pratique fixé à l'avance. Aucun regroupement des neuf scores provenant de plis externes qui se chevauchent n'est utilisé pour sélectionner un candidat. Les scores externes estiment la procédure et ne servent pas à sélectionner. Comptage CV : 486 fits internes + 15 réajustements externes = 501; sans HOG : 405 + 12 = 417.

Le pilote HOG est défini mais n'a pas été lancé : au plus 500 images train, SGD hinge (`alpha=0.0001`, équilibrage des classes, `k=all`) dans un worker supervisé, avec délai strict de 15 minutes incluant extraction et fit. Le parent peut terminer et joindre le worker si le temps est écoulé, si RAM disponible <1,5 Go, RSS ≥1,8 Go, si C: <2 Go, D: <5 Go, ou si le budget Phase 4.2 dépasse 500 Mo. Le précontrôle demande au moins 3 Go disponibles. La projection reste `fit observé × (2534/500) × 2`; au-dessus de 60 secondes, 42-E et E-R1 sont omis. Les exceptions de contrôles disque/mémoire/espace, erreurs ou code de sortie du worker et erreurs pilote sont enregistrés comme omissions après arrêt confirmé et nouvelle vérification des ressources pour la suite non-HOG; si nettoyage ou vérification échoue, tout le run s'arrête. Le statut distingue worker démarré, fit démarré et fit terminé. Le fit pilote reste séparé du budget CV : 502 appels de fit si le pilote passe; 418 s'il est démarré puis omis; 417 s'il est omis avant le fit.

La simplicité est une préférence déterministe pratique, pas une mesure universelle : moins de caractéristiques d'abord; SGD préfère alpha supérieur, Logistic Regression/SVM préfèrent C inférieur, KNN préfère plus de voisins et poids uniformes, RBF place `gamma=scale` avant les gamma numériques, et Extra Trees préfère profondeur/partie de variables plus petites, moins d'arbres et plus grande taille de feuille. L'ordre de famille sert uniquement de départage fixe. Le rapport futur séparera les moyennes externes des métriques OOF regroupées, inclura le détail par classe et distinguera les temps de sélection interne des temps des fits externes. Il enregistrera aussi les versions OS/Python/NumPy/scikit-learn/SciPy/Pillow, les informations CPU/RAM disponibles, les limites de threads configurées, la graine, la version du protocole et l'état du pilote; les données d'environnement indisponibles seront laissées nulles et signalées.

Code : `src/experiments/phase42_config.py` décrit les candidats et pipelines; `train_only_features.py` vérifie l'alignement et borne l'accès aux données; `phase42_runner.py` contient le runner et les garde-fous; `scripts/run_phase42.ps1` redirige les temporaires et exige le commutateur `-Execute`. Les résultats futurs seront isolés dans `results/phase4_2/` et `reports/phase4_2/`. Le protocole détaillé est dans `reports/phase4_2/phase42_protocol.md`. Pour exécuter uniquement les tests contractuels sûrs :

```powershell
$env:TEMP = (Join-Path (Get-Location) 'results\phase4_2\tmp')
$env:TMP = $env:TEMP
$env:PYTHONPYCACHEPREFIX = (Join-Path (Get-Location) 'results\phase4_2\pycache')
.\.venv\Scripts\python.exe -B -m unittest discover -s tests -p test_phase42.py -v
```

Ne pas lancer `scripts/run_phase42.ps1 -Execute` avant revue de l'implémentation et approbation explicite. Aucune valeur Phase 4.2 n'est actuellement un résultat mesuré.
