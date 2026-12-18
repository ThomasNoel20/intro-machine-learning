# Projet 3 : classification du type de navire

Installer les dépendances avec `pip install -r requirements.txt`, puis placer les CSV de `data.zip` dans `Data/`. Toutes les commandes se lancent depuis `projet3/`.

## Fichiers

| Fichier | Contenu |
|---|---|
| `common.py` | Chargement et nettoyage des données, folds communs, évaluation, sauvegarde des prédictions et des soumissions |
| `approach_features.py` | Approche 1 : features calculées à la main + arbres (RF, ExtraTrees, LightGBM) |
| `approach_sequence.py` | Approche 2 : séquences de positions + CNN 1D (PyTorch) |
| `approach_distance.py` | Approche 3 : trajectoires rééchantillonnées + kNN, SVM, régression logistique, MLP |
| `ensemble.py` | Ensemble final des trois approches |
| `analyse_features.py`, `analyse_sequence.py` | Analyse d'erreurs des approches 1 et 2 |
| `learning_curve_lgbm.py` | Courbe d'apprentissage de LightGBM |
| `tune_lgbm.py` | Comparaison de quelques réglages de LightGBM |
| `figure_length_by_class.py` | Figure des dimensions par classe (section 2.1 du rapport) |
| `clean_experiments.py` | Garde seulement le dernier essai de chaque approche dans `results/experiments.csv` |

## Lancer

Dans cet ordre, depuis `projet3/` :

```bash
python -m baseline.baseline_common      # baseline 1-NN du starter code
python -m src.approach_features         # approche 1 (dont LightGBM 5 graines)
python -m src.tune_lgbm                 # réglages LightGBM (Table 6 du rapport)
python -m src.approach_sequence         # approche 2
python -m src.approach_distance         # approche 3
python -m src.learning_curve_lgbm       # courbe d'apprentissage, lue par ensemble.py
python -m src.ensemble                  # ensemble final et soumission
```

Analyses et figures du rapport (écrites dans `report/figures/`) :

```bash
python -m src.analyse_features
python -m src.analyse_sequence
python src/figure_length_by_class.py
```

Chaque approche écrit ses probabilités dans `results/oof_<nom>.csv` (validation croisée sur `results/folds.csv`) et `results/test_<nom>.csv`. L'ensemble relit ces fichiers et écrit la soumission dans `submissions/`.

`results/folds.csv` est déjà commité : ne pas le régénérer.
