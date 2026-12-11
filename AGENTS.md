# Guide de travail pour EcoSort AI

Ce fichier définit les objectifs et les règles de travail du projet. Toute personne ou tout agent qui modifie le dépôt doit le lire avant de commencer. Il décrit les décisions actuelles; il doit être mis à jour dans le même changement que toute décision durable qui modifie le périmètre, les données, l'architecture ou la méthodologie.

## 1. Objectif du projet

EcoSort AI est un projet individuel académique de classification d'images de déchets. Il doit comparer des méthodes de machine learning supervisé classiques à partir de caractéristiques d'images conçues et calculées explicitement.

L'approche principale est la **classification traditionnelle avec des caractéristiques faites à la main**. Les CNN, les réseaux de neurones profonds et les modèles de vision préentraînés ne remplacent pas cette approche dans les expériences principales. Ils ne sont à considérer que comme contexte ou comparaison distincte si le professeur et l'étudiant le demandent.

Le projet doit être compréhensible et reproductible par un étudiant en ingénierie. Expliquer les choix, les concepts ML et les limites; ne pas livrer de gros blocs de code inexpliqués.

## 2. Données et décisions actuelles

- Jeu de données de référence : **RealWaste**, publié par l'UCI Machine Learning Repository, DOI `10.24432/C5SS4G`, licence CC BY 4.0.
- Source actuellement utilisée : miroir public Hugging Face `shahzaibvohra/realwaste`, parce que le téléchargement direct UCI s'interrompait. Le miroir annonce les mêmes 4 752 images, neuf catégories, effectifs de classe, résolution 524 × 524 et licence CC BY 4.0. Ces métadonnées et effectifs ont été vérifiés localement; l'identité binaire de chaque image avec l'archive UCI n'a pas été vérifiée.
- Le miroir contient un fichier supplémentaire `readme.md` dont le contenu est une image JPEG sans étiquette. Le script d'inspection le signale comme chemin inattendu et l'exclut des 4 752 images étiquetées. Ne pas lui attribuer une classe par supposition.
- Les effectifs observés et publiés sont : Cardboard 461, Food Organics 411, Glass 420, Metal 790, Miscellaneous Trash 495, Paper 500, Plastic 921, Textile Trash 318 et Vegetation 436.
- Conserver la citation et l'attribution du jeu de données dans la documentation et dans les livrables qui réutilisent des données ou des images. Ne pas inclure les images du jeu de données dans Git.
- Le dépôt privilégie actuellement le dossier Git LFS `data/raw/realwaste-hf`; l'inspecteur prend aussi en charge l'archive UCI complète `data/raw/realwaste.zip`.

## 3. Architecture

### Structure présente

```text
EcoSort_AI/
├── AGENTS.md
├── README.md
├── requirements.txt
├── data/
│   ├── raw/          # Données d'origine; exclues de Git
│   └── processed/    # Matrices de caractéristiques reproductibles
├── reports/          # Figures de l'inspection et des caractéristiques
└── src/
    ├── data_catalog.py
    ├── inspect_dataset.py
    ├── features/
    ├── feature_smoke.py
    ├── visualize_features.py
    └── build_feature_dataset.py
    ├── experiments/      # validation croisée, métriques et rapports
    └── models/           # pipelines scikit-learn traditionnels
results/phase3/           # split, mesures et métadonnées d'expérience
tests/
├── test_features.py
└── test_experiments.py
```

### Organisation à faire évoluer par étapes

Ajouter des modules seulement lorsque la phase correspondante commence; ne pas construire toute l'application avant d'avoir validé les données et les caractéristiques.

- `src/features/` : extraction des descripteurs couleur, LBP, HOG et, si justifié, géométriques.
- `tests/` : tests unitaires de prétraitement et d'extraction.
- `src/models/` : pipelines scikit-learn, entraînement, chargement et prédiction.
- `src/experiments/` : configurations, validation croisée, comparaisons et mesures.
- `app/` : application Streamlit, ajoutée après validation du meilleur pipeline.
- `reports/` : graphiques, tableaux et résumés reproductibles; distinguer les résultats mesurés des valeurs attendues ou publiées.
- `reports/external_testing/` : notes exploratoires sur des images externes, séparées des évaluations RealWaste.
- `scripts/predict_image.py` : prédiction ponctuelle avec le pipeline gelé, sans réentraînement.

L'application envisagée comprend un tableau de bord, l'import et la classification d'une image, des visualisations des caractéristiques, la comparaison des modèles, l'historique des prédictions, des conseils de recyclage et des visualisations de performance. SQLite est facultatif et ne doit être ajouté que si la persistance locale est réellement utile.

## 4. Extraction des caractéristiques

Garder des blocs de caractéristiques séparables afin de comparer les familles seules et combinées, sur les mêmes partitions de données.

### Prétraitement retenu

- Corriger l'orientation EXIF, convertir en RGB, puis redimensionner à 96 × 96 avec Pillow et LANCZOS. RealWaste est carré (524 × 524), donc ce redimensionnement ne change pas son rapport largeur/hauteur.
- Créer RGB `uint8`, RGB et HSV `float32` dans `[0, 1]`, niveaux de gris `float32` pour HOG et niveaux de gris `uint8` pour LBP.
- En cas de fichier illisible, lever une erreur contenant le chemin; ne pas ignorer silencieusement un échantillon.
- Garder ce prétraitement partagé par extraction, visualisation et futures prédictions.

### Couleur

- Calculer des histogrammes RGB et HSV avec 8 bins par canal, plage `[0, 1]`, normalisés par le nombre de pixels.
- Concaténer les moyennes et écarts-types des six canaux RGB/HSV.
- Dimension retenue : 60 caractéristiques couleur (48 histogrammes + 12 statistiques).
- Comparer au minimum couleur seule et couleur dans le vecteur combiné.

### Texture : LBP

- Calculer Local Binary Patterns sur une image en niveaux de gris.
- Paramètres retenus : `P=8`, `R=1`, méthode `uniform`; utiliser 10 bins (P+2) normalisés par le nombre de pixels.
- Dimension retenue : 10 caractéristiques LBP.

### Contours et forme : HOG

- Calculer Histogram of Oriented Gradients sur une taille d'image standardisée.
- Paramètres retenus : 9 orientations, cellules 8 × 8 pixels, blocs 2 × 2 cellules, normalisation `L2-Hys`, image 96 × 96.
- Dimension retenue : 4 356 caractéristiques HOG.
- HOG est le descripteur de gradient/forme principal; comparer HOG seul et dans le vecteur combiné.

### Assemblage et artefacts de Phase 2

- Le bloc combiné est concaténé dans l'ordre couleur + LBP + HOG, soit 4 426 colonnes.
- Utiliser `float32`, vérifier que les vecteurs et matrices sont finis et conserver un nom stable pour chaque colonne.
- Une ligne du tableau représente une image; les matrices `X_*`, l'étiquette `y` et le chemin relatif sont alignés par indice. Les fichiers de sortie sont `data/processed/feature_matrices.npz` et `data/processed/feature_manifest.json`.
- Les visualisations de diagnostic sont enregistrées dans `reports/feature_diagnostics.png`. Les tests utilisent le module standard `unittest`.
- Ne pas ajuster de classifieur, faire de découpage train/test ou commencer la Phase 3 pendant l'extraction.

### Géométrie (optionnelle)

Les mesures de contour (aire, périmètre, circularité, rapport d'aspect) ne sont pertinentes que si l'objet peut être isolé de façon défendable. Le fond réel, les objets superposés et le désordre du site peuvent rendre la segmentation ambiguë. Justifier et visualiser la segmentation avant d'ajouter ces mesures; les traiter comme une expérience optionnelle, pas comme une hypothèse acquise.

## 5. Classifieurs supervisés

Comparer au minimum les modèles suivants avec le même protocole et les mêmes partitions :

- **K plus proches voisins (KNN)** : explorer le nombre de voisins, la pondération et la distance; mettre à l'échelle les caractéristiques dans le pipeline.
- **SVM** : comparer des noyaux linéaire et RBF, ajuster `C` et, pour RBF, `gamma`; inclure `class_weight="balanced"` dans l'étude du déséquilibre.
- **Forêt aléatoire** : ajuster notamment le nombre d'arbres, `max_features` et la profondeur; comparer les options de pondération de classes prises en charge.
- **Régression logistique** : utiliser la formulation multiclasse appropriée, une mise à l'échelle des caractéristiques et une régularisation ajustée; mesurer l'effet de la pondération des classes.
- **Gradient boosting** : facultatif; ajouter seulement si sa méthode est décrite et son coût raisonnable pour le projet.

Les transformations apprises (standardisation, PCA, sélection de caractéristiques ou imputation) doivent être intégrées aux `Pipeline`/`ColumnTransformer` scikit-learn. Une même extraction déterministe définie sans regarder les étiquettes peut être calculée à l'avance, mais les étapes apprises doivent être ajustées exclusivement sur les données d'entraînement de chaque pli.

## 6. Méthodologie expérimentale et prévention des fuites

1. Inspecter les fichiers, les étiquettes, les dimensions, les images illisibles, les doublons exacts et les fichiers inattendus avant l'extraction des caractéristiques.
2. Garder un jeu de test final stratifié, mis de côté une seule fois. Ne pas l'utiliser pour choisir les caractéristiques, les hyperparamètres, les seuils ou le prétraitement.
3. Réaliser la sélection des hyperparamètres et les comparaisons par validation croisée sur l'ensemble d'entraînement seulement. Utiliser les mêmes plis et la même graine lorsqu'on compare les variantes.
4. Ajuster dans chaque pli toutes les transformations apprises, dont la standardisation et la PCA. Ne jamais calculer ces paramètres sur tout le jeu de données avant la validation croisée.
5. Comparer les classifieurs avec un même bloc de caractéristiques, puis comparer couleur seule, LBP seul, HOG seul et combinaison avec un protocole identique.
6. Étudier le déséquilibre avec des poids de classes lorsque le classifieur les prend en charge; ne pas rééquilibrer le jeu de test. Toute stratégie de rééchantillonnage doit être appliquée à l'intérieur des plis d'entraînement seulement.
7. Considérer la PCA comme une variante facultative placée dans le pipeline. Ajuster le nombre de composantes sur les plis d'entraînement; rapporter la variance expliquée si elle aide à interpréter la réduction.
8. Une fois les choix figés, réentraîner le pipeline retenu sur l'ensemble d'entraînement complet et évaluer le jeu de test final une seule fois.
9. Enregistrer la graine, les partitions, les paramètres, la version des bibliothèques, le temps d'entraînement, le temps de prédiction et le protocole de mesure.

Ne pas inventer ni extrapoler des résultats. Distinguer clairement les résultats réellement calculés, les informations publiées par UCI ou le miroir, et les hypothèses de travail. Si des quasi-doublons ou une origine commune des images deviennent plausibles, définir une stratégie de groupement avant le découpage et documenter son effet.

### État des baselines Phase 3 (26 novembre 2026)

- Le split initial est stratifié à 80/20, graine 42, et enregistré dans `results/phase3/split_indices.npz` : 3 801 lignes d'entraînement et 951 lignes de test. Le test n'a pas été utilisé pour la sélection ni scoré dans cette étape.
- La validation utilise `StratifiedKFold(n_splits=3, shuffle=True, random_state=42)` uniquement sur l'entraînement. Les mêmes plis sont partagés entre les modèles et familles de caractéristiques.
- 22 combinaisons ont été exécutées. La seule omission est RBF SVM × HOG/Combined : noyaux multiclasses potentiellement coûteux à environ 3 800 exemples et 4 356/4 426 dimensions.
- Le modèle nommé « Linear SVM » utilise `SGDClassifier(loss="hinge", max_iter=1000, tol=1e-3)` dans un pipeline standardisé. `LinearSVC` n'a pas terminé une validation HOG dans un délai pratique; l'optimiseur SGD à perte hinge a été retenu pour garder une formulation linéaire à marge et couvrir les quatre blocs. Mentionner cette nuance dans les interprétations.
- Les modèles linéaires et KNN utilisent `StandardScaler` dans le pipeline, ajusté dans chaque pli. Les arbres ne sont pas mis à l'échelle et s'exécutent séquentiellement (`n_jobs=1`) après une erreur mémoire observée avec l'exécution parallèle sur Extra Trees × HOG.
- Baselines à paramètres fixes : Logistic Regression `max_iter=2000`; RBF SVM noyau RBF; Random Forest et Extra Trees 100 arbres; KNN 5 voisins. Aucun réglage, poids de classe ou PCA n'a été fait dans cette étape.
- Résultats mesurés : CSV et métadonnées dans `results/phase3/`; rapport et figures dans `reports/phase3/`. Le meilleur Macro-F1 CV observé est 0,7082 pour Extra Trees × Color; ce n'est pas un score test ni une sélection de modèle final.
- Les prochaines comparaisons (réglages, poids de classes, éventuelle PCA) doivent garder le split et les plis reproductibles, et ne pas utiliser le test avant le choix figé du modèle.

### État du réglage Phase 4 (26 novembre 2026)

- Le réglage a été exécuté uniquement sur les 3 801 lignes d'entraînement Phase 3. Une partition interne développement/sélection et des plis StratifiedKFold à 3 partitions partagés ont été générés à partir de ces lignes; les index du test final n'ont pas été chargés ni scorés.
- Le plan comptait 11 références de configurations Phase 3 et 56 candidats aléatoires. 55 candidats aléatoires ont terminé, soit 66 configurations et 198 ajustements CV. Un candidat Random Forest × Combined (`random_004`, `max_features=0.5`, 150 arbres, profondeur 40, poids équilibrés) a été omis après plusieurs minutes sans terminer son premier pli; voir `results/phase4/omitted_candidates.json`.
- La meilleure configuration selon la partition interne de sélection est RBF SVM × Color, `C=10`, `gamma=scale`, `class_weight=balanced`, Macro-F1 interne 0,7336. Ce score sert à la sélection et n'est pas une estimation indépendante finale. Le pipeline est ajusté sur les 3 801 observations d'entraînement et reste non évalué sur le test.
- Linear SVM (`SGDClassifier` à perte hinge) × Combined a déclenché un avertissement `max_iter` lors de la sélection interne; documenter cette limite en interprétant le résultat.
- Les artefacts sont isolés dans `results/phase4/` et `reports/phase4/`. Les temporaires et caches Python, joblib, Matplotlib et pip sont redirigés sous `results/phase4/` sur D:, avec exécution séquentielle et limites de threads à 1. Les hachages de 13 artefacts Phase 2/3 sont identiques après le run.
- Commandes : `./scripts/run_phase4.ps1 -Tests`, `./scripts/run_phase4.ps1 -Smoke`; relancer toute la recherche avec `./scripts/run_phase4.ps1` (coûteux).

### État de l'évaluation finale Phase 5 (26 novembre 2026)

- Le pipeline Phase 4 sauvegardé a été contrôlé par SHA-256 (`fc781b3a848755d5f58c722d3b9dce39270729ac3e841a08f86d439e903b50c1`), structure `StandardScaler` + SVC RBF, paramètres `C=10`, `gamma=scale`, `class_weight=balanced`, 60 caractéristiques Color, neuf classes et ajustement sur 3 801 observations.
- Le split Phase 3 (`seed=42`, stratifié 80/20) a été validé : 3 801 indices train, 951 indices test, aucune intersection et couverture des 4 752 lignes. Le modèle n'a été appelé en prédiction qu'une fois sur les 951 observations test; aucun fit, réglage ou sélection supplémentaire n'a eu lieu.
- Résultats test mesurés : accuracy 0,7592, Macro Precision 0,7565, Macro Recall 0,7682, Macro-F1 0,7609, Weighted F1 0,7579. Le test est maintenant consommé pour cette évaluation finale; ne pas le réutiliser pour optimiser le modèle.
- Les erreurs fréquentes observées sont Plastic → Glass (13), Metal → Plastic (12), Plastic → Miscellaneous Trash (12) et Miscellaneous Trash → Vegetation (9). Cette analyse reste descriptive et ne doit pas entraîner de modification du pipeline sur ce test.
- Les sorties sont dans `results/phase5/` et `reports/phase5/`. Le CSV `test_predictions.csv` a été écrit immédiatement après l'unique prédiction. Le contrôle d'intégrité des 37 fichiers durables Phase 2/3/4 a réussi (`preservation_check.json`, aucun écart).
- Les résultats Phase 3 CV (meilleur Macro-F1 0,7082, Extra Trees × Color) et le score de sélection Phase 4 (0,7336) sont des protocoles distincts; ils ne sont pas directement comparables à la mesure finale sur test.
- La prédiction a pris 0,280 s pour 951 images (0,294 ms/image) sur Windows 11, Python 3.15 et scikit-learn 1.9.1. Cette mesure dépend du matériel et de la charge.

## 7. Évaluation et présentation des résultats

Rapporter au minimum :

- exactitude;
- précision, rappel et F1 macro, avec définition de la moyenne;
- matrice de confusion avec les noms de classes dans un ordre fixe;
- temps d'entraînement et temps de prédiction, en précisant le nombre d'images mesurées et le matériel si disponible.

Ajouter les scores par classe et, si utile, les moyennes pondérées pour éclairer l'effet du déséquilibre; ne pas substituer l'accuracy au F1 macro. Présenter les résultats avec les détails de validation, les paramètres retenus et les limites. Ne pas comparer des temps mesurés sur des environnements différents comme s'ils étaient directement équivalents.

## 8. Conventions de code

- Python lisible, noms explicites en anglais dans le code et explications/documentation du projet en français ou bilingues selon le document.
- Suivre PEP 8, utiliser des annotations de type utiles, des fonctions courtes et des modules organisés par responsabilité.
- Construire les chemins avec `pathlib.Path`; éviter les chemins absolus propres à une machine.
- Centraliser les paramètres d'expérience, les graines et les noms de classes; éviter les nombres magiques dispersés.
- Écrire des fonctions réutilisables et déterministes pour l'extraction, la préparation, l'entraînement et le rapport.
- Ne pas écraser silencieusement des rapports, modèles ou partitions existants; indiquer où sont écrits les artefacts.
- Ne pas enregistrer de secrets, de données privées ou d'images brutes dans le dépôt. Respecter `.gitignore` pour les données et environnements.
- Garder les dépendances nécessaires à portée du projet dans `requirements.txt`; expliquer toute nouvelle bibliothèque et éviter les dépendances redondantes.
- `scikit-image==0.27.0rc1` est actuellement épinglé parce que l'interpréteur du poste est Python 3.15 et cette préversion fournit une roue Windows CPython 3.15. C'est une préversion; si l'interpréteur ou la compatibilité stable change, vérifier puis remplacer ce choix et mettre à jour le guide.

## 9. Règles de travail par étapes

- Travailler par phases et ne pas passer à l'étape suivante avant d'avoir compris et validé la précédente avec l'étudiant.
- Phase 1 : structure, acquisition, inspection et visualisation des données. La phase actuelle est terminée pour le miroir téléchargé; les effectifs, dimensions et problèmes observés sont documentés ci-dessus.
- Phase 2 : prétraitement 96 × 96 EXIF/RGB, histogrammes/statistiques couleur, LBP, HOG et matrices séparées/combinées. Cette phase est implémentée et vérifiée sur un petit échantillon et les 4 752 images; aucun classifieur n'a été entraîné **pendant cette phase**.
- Phase 3 : protocole initial sans fuite et baselines CV terminés.
- Phase 4 : réglage terminé sur les seules données d'entraînement.
- Phase 5 : évaluation finale unique du pipeline gelé sur le split test autorisé, terminée. Le test ne doit plus servir à l'optimisation.
- Phase 6 : construire l'application Streamlit autour du pipeline validé et des métriques mesurées; ne pas laisser l'application réentraîner implicitement des modèles.
- Avant d'ajouter beaucoup de code, expliquer le but du fichier, son rôle dans l'architecture et la commande qui permet de l'utiliser.
- Fournir des commandes exactes adaptées à PowerShell sous Windows et à l'emplacement réel du dépôt.
- Ne pas télécharger de nouveau le jeu de données si une copie complète et vérifiée est déjà présente.
- Ne pas ajouter ou exécuter une suite de tests sans demande; lorsqu'une vérification est demandée, indiquer précisément ce qui a été exécuté et son résultat.
- Si une décision de projet change, mettre à jour ce guide et les documents directement concernés dans le même changement, puis expliquer la modification à l'étudiant.

### Addendum Phase 4.2 — expériences complémentaires implémentées, non exécutées

- Phase 4.2 est une extension expérimentale distincte après la Phase 5. Son code et ses tests sont en place; aucune extraction, expérience, validation croisée, prédiction ou sélection supplémentaire n'a été exécutée. Ne pas commencer la Phase 6 avant revue et approbation explicites de ces expériences.
- Le registre immuable contient 54 candidats, références incluses : 42-A RBF SVM Color+LBP (18 + A-R1 Color), 42-B KNN Color+LBP (12 + B-R1 Color), 42-C Extra Trees Color+LBP (4 + C-R1 Color), 42-D Logistic Regression/SGD hinge sur Combined avec `SelectKBest` (8), et 42-E SGD hinge Color+HOG (8 + E-R1 Color). Si le pilote HOG échoue, omettre 42-E et E-R1 : 45 candidats, 4 groupes.
- Le protocole prévu est une CV imbriquée stratifiée 3×3. Les plis internes sont communs à tous les candidats dans un même pli externe. Dans chaque pli, chaque groupe choisit un finaliste par one-SE sur ses trois scores internes, puis la sélection globale compare ces cinq finalistes sur les mêmes trois plis avec une seule règle one-SE. L'ancre est le candidat le plus simple parmi les candidats ayant exactement le meilleur score moyen; SE = écart-type échantillon des trois scores de l'ancre / `sqrt(3)`. Ne jamais agréger les neuf scores internes de plis externes chevauchants pour une sélection globale. Les plis externes estiment la procédure et n'en sélectionnent pas le résultat. Les OOF globales contiennent une ligne par indice original train uniquement.
- Budget exact : 54 × 3 plis internes × 3 plis externes = 486 ajustements, plus 5 groupes × 3 réajustements externes = 15, total 501. Si HOG est omis : 45 candidats, 405 ajustements internes + 12 externes = 417. Aucun réajustement final/global n'est ajouté à ce compte.
- Le lecteur de `train_only_features.py` demande seulement `train_idx` du split et les membres `image_paths`/`y` de l'archive Phase 2; il ne demande jamais `test_idx` ni de clé `X_*`. NumPy décompresse entièrement les deux membres de métadonnées séparés, puis seules les entrées train sont conservées. Leur ordre et leurs étiquettes sont validés contre `discover_labeled_images` avant toute ouverture d'image. Tout écart doit arrêter le run.
- Standardisation et `SelectKBest(f_classif)` restent dans les pipelines de pli; les arbres Extra Trees ne sont pas standardisés; `k="all"` désactive réellement la réduction. Ne charger qu'une famille de caractéristiques haute dimension à la fois.
- Le garde du pilote HOG est implémenté dans un worker tuable, mais ne doit pas être lancé sans approbation. Limites : au plus 500 images train, délai mur strict de 15 minutes comprenant extraction et fit, SGD hinge `alpha=0.0001`, poids balanced, `k=all`, projection `fit × (2534/500) × 2` et plafond projeté de 60 s. Démarrer avec ≥3 Go RAM disponibles; le parent surveille le worker et termine/joint si RAM système <1,5 Go, RSS ≥1,8 Go, C: <2 Go, D: <5 Go ou stockage Phase 4.2 >500 Mo. Les erreurs récupérables de surveillance/worker/pilote deviennent une omission HOG seulement après terminaison confirmée et revalidation des limites pour la suite non-HOG; tout échec de nettoyage ou de revalidation arrête le run. Enregistrer distinctement worker démarré, fit démarré et fit terminé. Le fit pilote est compté séparément : total CV reste 501 ou 417; total de tentatives de fit inclut +1 si le fit pilote a démarré.
- Les métadonnées Phase 4.2 futures incluent la version du protocole, graine, OS, Python, versions NumPy/scikit-learn/SciPy/Pillow, CPU, cœurs logiques, RAM installée, limites de threads configurées et statut/raison du pilote. Collecter sans accéder aux résultats Phase 5; conserver `null` et indiquer indisponible si un champ ne peut être obtenu.
- La simplicité est un départage opérationnel pré-déclaré, pas une mesure universelle : moins de colonnes d'abord; SGD préfère alpha plus élevé; Logistic Regression/RBF SVM préfèrent C plus faible; KNN préfère davantage de voisins, poids uniformes et p=2; RBF préfère gamma=scale puis gamma numérique croissant; Extra Trees préfère profondeur/fraction de variables plus faibles, moins d'arbres et plus grande taille de feuille. Les limites des proxys de gamma et de famille doivent rester explicites.
- Les exécutions futures sont séquentielles (`n_jobs=1`, BLAS=1), et temporaires/cache sont redirigés vers D:. Les seules destinations d'expérience sont `results/phase4_2/` et `reports/phase4_2/`; refuser tout écrasement. Ne jamais modifier Phase 1–5. Ne pas lire le contenu des artefacts Phase 5 pour les contrôles d'intégrité; conserver seulement leurs métadonnées fichier si une vérification de stabilité est nécessaire.
- Les tests Phase 4.2 sont isolés dans `tests/test_phase42.py` et utilisent des mocks pour éviter toute ouverture d'image réelle, extraction, fit ou prédiction. La suite historique ne doit être exécutée que si chaque test est d'abord confirmé sûr au regard de l'isolation du test final.

### Addendum — observations exploratoires sur images externes (2026-11-30)

- Six images fournies séparément ont été passées au script `scripts/predict_image.py` avec le pipeline Phase 5 gelé. Il s'agit d'observations qualitatives, pas d'une nouvelle évaluation ni d'un benchmark. Le modèle n'a pas été ajusté, réentraîné ou modifié.
- L'artefact reste `results/phase4/best_tuned_pipeline.joblib`, empreinte SHA-256 `fc781b3a848755d5f58c722d3b9dce39270729ac3e841a08f86d439e903b50c1`, pipeline Color de 60 caractéristiques. Les scores Phase 5 restent les seules métriques finales officielles; ne pas les recalculer ni les remplacer par ces observations.
- Les trois premières images représentent le même objet bouteille et ne sont pas des observations indépendantes. L'étiquette Cardboard de l'exemple correspondant était inférée du nom de fichier, sans validation indépendante. Cinq sorties sur six indiquent Miscellaneous Trash; cet échantillon sélectionné et minuscule ne mesure pas l'accuracy et ne suffit pas à conclure à un biais de classe.
- Sensibilité possible au fond ou au cadrage, décalage de domaine et limites des descripteurs globaux de couleur sont des hypothèses à tester, pas des causes établies. Les images externes doivent rester séparées de RealWaste, des matrices Phase 2 et des partitions historiques; ne pas s'en servir pour ajuster le modèle gelé.
- Pour une étude externe plus solide, obtenir des étiquettes vérifiées et plusieurs objets physiques distincts dans chacune des neuf classes. Les observations détaillées sont dans `reports/external_testing/external_prediction_observations_2026-11-30.md`.
- Phase 4.2 reste non exécutée; la porte d'approbation et de revue existante demeure en vigueur avant cette expérience. Phase 6 / Streamlit reste planifiée et n'a pas commencé.

